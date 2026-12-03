use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use bytes::Bytes;
use serde::ser::SerializeStruct;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::Result;
use crate::provider::{EmbeddingModelApi, LanguageModelApi};

pub type Api = String;
pub type ProviderId = String;
/// Provider-scoped environment overrides. Values take precedence over the
/// process environment.
pub type ProviderEnv = HashMap<String, String>;
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderHeaders(HashMap<String, Option<String>>);

impl ProviderHeaders {
    pub fn insert(
        &mut self,
        name: impl Into<String>,
        value: impl Into<Option<String>>,
    ) -> Option<Option<String>> {
        self.0.insert(name.into(), value.into())
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &Option<String>)> {
        self.0.iter()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<&Option<String>> {
        self.0.get(name)
    }
}

impl<K, V> FromIterator<(K, V)> for ProviderHeaders
where
    K: Into<String>,
    V: Into<Option<String>>,
{
    fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> Self {
        let mut headers = Self::default();
        for (name, value) in iter {
            headers.insert(name, value);
        }
        headers
    }
}

impl<'a> IntoIterator for &'a ProviderHeaders {
    type Item = (&'a String, &'a Option<String>);
    type IntoIter = std::collections::hash_map::Iter<'a, String, Option<String>>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl From<HashMap<String, String>> for ProviderHeaders {
    fn from(headers: HashMap<String, String>) -> Self {
        headers.into_iter().collect()
    }
}

fn is_false(value: &bool) -> bool {
    !value
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum KnownApi {
    OpenaiCompletions,
    OpenaiEmbeddings,
    OpenaiResponses,
    OpenaiImages,
    AnthropicMessages,
    OpenrouterImages,
    OpenaiDecisions,
    TypesafeSystemOne,
    LlamaCppClassify,
}

impl KnownApi {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenaiCompletions => "openai-completions",
            Self::OpenaiEmbeddings => "openai-embeddings",
            Self::OpenaiResponses => "openai-responses",
            Self::OpenaiImages => "openai-images",
            Self::AnthropicMessages => "anthropic-messages",
            Self::OpenrouterImages => "openrouter-images",
            Self::OpenaiDecisions => "openai-decisions",
            Self::TypesafeSystemOne => "typesafe-system-one",
            Self::LlamaCppClassify => "llama-cpp-classify",
        }
    }
}

impl From<KnownApi> for String {
    fn from(value: KnownApi) -> Self {
        value.as_str().to_string()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelThinkingLevel {
    Off,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl ModelThinkingLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Xhigh => "xhigh",
            Self::Max => "max",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "off" => Some(Self::Off),
            "minimal" => Some(Self::Minimal),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::Xhigh),
            "max" => Some(Self::Max),
            _ => None,
        }
    }
}

impl From<ThinkingLevel> for ModelThinkingLevel {
    fn from(value: ThinkingLevel) -> Self {
        match value {
            ThinkingLevel::Minimal => Self::Minimal,
            ThinkingLevel::Low => Self::Low,
            ThinkingLevel::Medium => Self::Medium,
            ThinkingLevel::High => Self::High,
            ThinkingLevel::Xhigh => Self::Xhigh,
            ThinkingLevel::Max => Self::Max,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ThinkingBudgets {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub minimal: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub low: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub medium: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub high: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum CacheRetention {
    None,
    #[default]
    Short,
    Long,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum Transport {
    Sse,
    Websocket,
    WebsocketCached,
    #[default]
    Auto,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum SessionAffinityFormat {
    #[default]
    Openai,
    OpenaiNosession,
    Openrouter,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ProviderResponse {
    pub status: u16,
    pub headers: HashMap<String, String>,
}

pub type PayloadHook = Arc<
    dyn Fn(Value, &Model) -> Pin<Box<dyn Future<Output = Result<Option<Value>>> + Send>>
        + Send
        + Sync,
>;
pub type ResponseHook = Arc<
    dyn Fn(ProviderResponse, &Model) -> Pin<Box<dyn Future<Output = Result<()>> + Send>>
        + Send
        + Sync,
>;

#[derive(Clone, Default)]
pub struct StreamOptions {
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
    pub cancellation_token: Option<CancellationToken>,
    pub api_key: Option<String>,
    pub transport: Option<Transport>,
    pub cache_retention: Option<CacheRetention>,
    pub session_id: Option<String>,
    pub on_payload: Option<PayloadHook>,
    pub on_response: Option<ResponseHook>,
    pub headers: ProviderHeaders,
    pub timeout_ms: Option<u64>,
    pub websocket_connect_timeout_ms: Option<u64>,
    /// Maximum retry attempts for providers that support client-side retries.
    pub max_retries: Option<u32>,
    /// Maximum delay in milliseconds to wait when the server requests a long
    /// retry delay. If the requested delay exceeds this value, the request
    /// fails immediately. Defaults to 60 seconds; set to zero to disable the
    /// cap.
    pub max_retry_delay_ms: Option<u64>,
    pub http_client: Option<reqwest::Client>,
    pub metadata: Option<Value>,
    /// Provider-scoped environment values. These take precedence over process
    /// environment variables for provider configuration.
    pub env: ProviderEnv,
    pub provider_options: HashMap<String, Value>,
}

#[derive(Clone, Default)]
pub struct RequestOptions {
    pub cancellation_token: Option<CancellationToken>,
    pub api_key: Option<String>,
    pub on_payload: Option<PayloadHook>,
    pub on_response: Option<ResponseHook>,
    pub headers: ProviderHeaders,
    pub timeout_ms: Option<u64>,
    /// Maximum retry attempts for providers that support client-side retries.
    pub max_retries: Option<u32>,
    /// Maximum delay in milliseconds to wait when the server requests a long
    /// retry delay. If the requested delay exceeds this value, the request
    /// fails immediately. Defaults to 60 seconds; set to zero to disable the
    /// cap.
    pub max_retry_delay_ms: Option<u64>,
    pub http_client: Option<reqwest::Client>,
}

#[derive(Clone, Default)]
pub struct ImageGenerationOptions {
    pub base: StreamOptions,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EmbeddingEncodingFormat {
    #[default]
    Float,
    Base64,
}

impl EmbeddingEncodingFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Base64 => "base64",
        }
    }
}

#[derive(Clone, Default)]
pub struct EmbeddingOptions {
    pub base: RequestOptions,
    pub dimensions: Option<u32>,
    pub encoding_format: Option<EmbeddingEncodingFormat>,
    pub user: Option<String>,
    /// Overrides the model's `compat.openai_embeddings.media_format` for
    /// this call.
    pub media_format: Option<EmbeddingMediaFormat>,
}

impl EmbeddingOptions {
    pub fn builder() -> EmbeddingOptionsBuilder {
        EmbeddingOptionsBuilder::default()
    }
}

/// Builds [`EmbeddingOptions`].
///
/// ```
/// use ai::{EmbeddingEncodingFormat, EmbeddingOptions};
///
/// let options = EmbeddingOptions::builder()
///     .dimensions(512)
///     .encoding_format(EmbeddingEncodingFormat::Float)
///     .timeout_ms(30_000)
///     .build();
/// assert_eq!(options.dimensions, Some(512));
/// ```
#[derive(Clone, Default)]
pub struct EmbeddingOptionsBuilder {
    options: EmbeddingOptions,
}

impl EmbeddingOptionsBuilder {
    /// Asks for vectors of this size (models trained with Matryoshka
    /// representation learning).
    pub fn dimensions(mut self, dimensions: u32) -> Self {
        self.options.dimensions = Some(dimensions);
        self
    }

    pub fn encoding_format(mut self, encoding_format: EmbeddingEncodingFormat) -> Self {
        self.options.encoding_format = Some(encoding_format);
        self
    }

    pub fn user(mut self, user: impl Into<String>) -> Self {
        self.options.user = Some(user.into());
        self
    }

    /// Overrides the model's media format for this call.
    pub fn media_format(mut self, media_format: EmbeddingMediaFormat) -> Self {
        self.options.media_format = Some(media_format);
        self
    }

    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        self.options.base.api_key = Some(api_key.into());
        self
    }

    pub fn timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.options.base.timeout_ms = Some(timeout_ms);
        self
    }

    pub fn max_retries(mut self, max_retries: u32) -> Self {
        self.options.base.max_retries = Some(max_retries);
        self
    }

    pub fn headers(mut self, headers: ProviderHeaders) -> Self {
        self.options.base.headers = headers;
        self
    }

    pub fn cancellation_token(mut self, token: CancellationToken) -> Self {
        self.options.base.cancellation_token = Some(token);
        self
    }

    pub fn http_client(mut self, http_client: reqwest::Client) -> Self {
        self.options.base.http_client = Some(http_client);
        self
    }

    pub fn build(self) -> EmbeddingOptions {
        self.options
    }
}

/// One thing to embed: text, or the encoded bytes of an image or a sound.
///
/// Images and audio need an embedding model that declares them in
/// `Model.input` (see [`ModelBuilder::input`](crate::ModelBuilder::input)).
#[derive(Clone, PartialEq, Eq)]
pub enum EmbeddingInput {
    Text(String),
    /// An encoded image (PNG, JPEG, WebP, ...) and its `image/*` MIME type.
    Image {
        data: Bytes,
        mime_type: String,
    },
    /// An encoded sound (WAV, MP3, ...) and its `audio/*` MIME type.
    Audio {
        data: Bytes,
        mime_type: String,
    },
}

impl EmbeddingInput {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text(text.into())
    }

    pub fn image(data: impl Into<Bytes>, mime_type: impl Into<String>) -> Self {
        Self::Image {
            data: data.into(),
            mime_type: mime_type.into(),
        }
    }

    pub fn audio(data: impl Into<Bytes>, mime_type: impl Into<String>) -> Self {
        Self::Audio {
            data: data.into(),
            mime_type: mime_type.into(),
        }
    }

    #[must_use]
    pub fn is_text(&self) -> bool {
        matches!(self, Self::Text(_))
    }

    /// The model input this needs.
    #[must_use]
    pub fn modality(&self) -> ModelInput {
        match self {
            Self::Text(_) => ModelInput::Text,
            Self::Image { .. } => ModelInput::Image,
            Self::Audio { .. } => ModelInput::Audio,
        }
    }

    /// Bytes of content: UTF-8 text, or the encoded media before base64.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Text(text) => text.len(),
            Self::Image { data, .. } | Self::Audio { data, .. } => data.len(),
        }
    }

    /// Checks what the server would reject anyway: empty content, or a MIME
    /// type that does not match the kind.
    pub(crate) fn validate(&self) -> crate::Result<()> {
        let (kind, mime_type, prefix) = match self {
            Self::Text(text) if text.is_empty() => {
                return Err(crate::Error::Validation(
                    "embedding text input is empty".to_string(),
                ));
            }
            Self::Text(_) => return Ok(()),
            Self::Image { mime_type, .. } => ("image", mime_type, "image/"),
            Self::Audio { mime_type, .. } => ("audio", mime_type, "audio/"),
        };
        if self.byte_len() == 0 {
            return Err(crate::Error::Validation(format!(
                "embedding {kind} input is empty"
            )));
        }
        let essence = mime_type.split(';').next().unwrap_or_default().trim();
        if !essence.to_ascii_lowercase().starts_with(prefix) || mime_type.contains(',') {
            return Err(crate::Error::Validation(format!(
                "embedding {kind} input has MIME type {mime_type:?}, expected {prefix}*"
            )));
        }
        Ok(())
    }
}

impl std::fmt::Debug for EmbeddingInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Text(text) => f.debug_tuple("Text").field(text).finish(),
            Self::Image { data, mime_type } => f
                .debug_struct("Image")
                .field("mime_type", mime_type)
                .field("bytes", &data.len())
                .finish(),
            Self::Audio { data, mime_type } => f
                .debug_struct("Audio")
                .field("mime_type", mime_type)
                .field("bytes", &data.len())
                .finish(),
        }
    }
}

impl From<String> for EmbeddingInput {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}

impl From<&str> for EmbeddingInput {
    fn from(text: &str) -> Self {
        Self::Text(text.to_string())
    }
}

impl From<&String> for EmbeddingInput {
    fn from(text: &String) -> Self {
        Self::Text(text.clone())
    }
}

impl From<Box<str>> for EmbeddingInput {
    fn from(text: Box<str>) -> Self {
        Self::Text(text.into())
    }
}

impl From<std::borrow::Cow<'_, str>> for EmbeddingInput {
    fn from(text: std::borrow::Cow<'_, str>) -> Self {
        Self::Text(text.into_owned())
    }
}

/// A chat image (base64) as an embedding input.
impl TryFrom<ImageContent> for EmbeddingInput {
    type Error = crate::Error;

    fn try_from(image: ImageContent) -> crate::Result<Self> {
        use base64::Engine as _;
        let data = base64::engine::general_purpose::STANDARD
            .decode(image.data.as_bytes())
            .map_err(|error| {
                crate::Error::Validation(format!("image data is not base64: {error}"))
            })?;
        Ok(Self::image(data, image.mime_type))
    }
}

/// The request shape for image and audio inputs. OpenAI's API has none, so
/// servers differ. Set it on the model with
/// [`ModelBuilder::embedding_media_format`](crate::ModelBuilder::embedding_media_format).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum EmbeddingMediaFormat {
    /// llama.cpp's `llama-server` (also through LiteLLM, which passes the
    /// items on): every input is an `input` item, text as a string and media
    /// as OpenAI chat content parts, `{"content": [{"type": "image_url", ...}]}`
    /// or `input_audio`.
    #[default]
    ContentParts,
    /// vLLM: every input, text too, is one conversation in a batched
    /// `messages` list, `[[{"role": "user", "content": [part]}], ...]`, so
    /// text and media get the same chat template.
    ChatMessages,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum EmbeddingVector {
    Float(Vec<f32>),
    /// Little-endian `f32`s, base64-encoded, as `encoding_format: "base64"` returns them.
    Base64(String),
}

impl EmbeddingVector {
    /// The vector's numbers, decoding a base64 vector.
    pub fn to_f32(&self) -> Result<Vec<f32>> {
        match self {
            Self::Float(values) => Ok(values.clone()),
            Self::Base64(encoded) => {
                use base64::Engine as _;
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(encoded)
                    .map_err(|e| {
                        crate::Error::InvalidProviderResponse(format!("base64 embedding: {e}"))
                    })?;
                if bytes.len() % 4 != 0 {
                    return Err(crate::Error::InvalidProviderResponse(format!(
                        "base64 embedding of {} bytes is not whole f32s",
                        bytes.len()
                    )));
                }
                Ok(bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect())
            }
        }
    }
}

// Read through `Value` rather than derive `#[serde(untagged)]`: an untagged enum buffers numbers
// as maps when serde_json's `arbitrary_precision` feature is on, as some applications turn it on,
// and then no variant matches. `Value` reads those maps back as numbers, so this also holds when
// an `EmbeddingVector` sits inside a caller's untagged or flattened type.
impl<'de> Deserialize<'de> for EmbeddingVector {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        match Value::deserialize(deserializer)? {
            Value::String(encoded) => Ok(Self::Base64(encoded)),
            Value::Array(values) => values
                .iter()
                .map(|value| {
                    value.as_f64().map(|number| number as f32).ok_or_else(|| {
                        de::Error::custom("an embedding holds a value that is not a number")
                    })
                })
                .collect::<std::result::Result<_, _>>()
                .map(Self::Float),
            _ => Err(de::Error::custom(
                "an embedding is neither numbers nor a base64 string",
            )),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingUsage {
    #[serde(default)]
    pub prompt_tokens: u32,
    #[serde(default)]
    pub total_tokens: u32,
    /// Prompt tokens the server served from its cache, when it says.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Embedding {
    pub embedding: EmbeddingVector,
    pub model: String,
    /// `None` when the server sent no `usage`.
    pub usage: Option<EmbeddingUsage>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingBatch {
    pub embeddings: Vec<EmbeddingVector>,
    pub model: String,
    /// `None` when the server sent no `usage`.
    pub usage: Option<EmbeddingUsage>,
}

impl EmbeddingBatch {
    /// Every vector's numbers, whichever encoding the server sent.
    pub fn vectors(&self) -> Result<Vec<Vec<f32>>> {
        self.embeddings
            .iter()
            .map(EmbeddingVector::to_f32)
            .collect()
    }
}

#[derive(Clone, Default)]
pub struct SimpleStreamOptions {
    pub stream: StreamOptions,
    pub reasoning: Option<ModelThinkingLevel>,
    pub thinking_budgets: Option<ThinkingBudgets>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextSignatureV1 {
    pub v: u8,
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phase: Option<TextPhase>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextPhase {
    Commentary,
    FinalAnswer,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TextContent {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_signature: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ThinkingContent {
    pub thinking: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_signature: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub redacted: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageContent {
    pub data: String,
    pub mime_type: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum UserContent {
    #[serde(rename = "text")]
    Text(TextContent),
    #[serde(rename = "image")]
    Image(ImageContent),
}

impl UserContent {
    pub fn text<T: Into<String>>(text: T) -> Self {
        Self::Text(TextContent {
            text: text.into(),
            text_signature: None,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ToolResultContent {
    #[serde(rename = "text")]
    Text(TextContent),
    #[serde(rename = "image")]
    Image(ImageContent),
}

impl ToolResultContent {
    pub fn text<T: Into<String>>(text: T) -> Self {
        Self::Text(TextContent {
            text: text.into(),
            text_signature: None,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum AssistantContent {
    #[serde(rename = "text")]
    Text(TextContent),
    #[serde(rename = "thinking")]
    Thinking(ThinkingContent),
    #[serde(rename = "toolCall")]
    ToolCall(ToolCall),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum UserMessageContent {
    Text(String),
    Parts(Vec<UserContent>),
}

impl Default for UserMessageContent {
    fn default() -> Self {
        Self::Parts(Vec::new())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageCost {
    pub input: f64,
    pub output: f64,
    #[serde(rename = "cacheRead")]
    pub cache_read: f64,
    #[serde(rename = "cacheWrite")]
    pub cache_write: f64,
    pub total: f64,
}

impl Default for UsageCost {
    fn default() -> Self {
        Self {
            input: 0.0,
            output: 0.0,
            cache_read: 0.0,
            cache_write: 0.0,
            total: 0.0,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Usage {
    pub input: u32,
    pub output: u32,
    pub cache_read: u32,
    pub cache_write: u32,
    /// Subset of `cache_write` written with one-hour retention. Only
    /// Anthropic reports this split.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_write_1h: Option<u32>,
    /// Reasoning/thinking tokens when the provider reports them. This is a
    /// subset of `output`, which already includes these tokens.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<u32>,
    pub total_tokens: u32,
    pub cost: UsageCost,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum StopReason {
    Stop,
    Length,
    ToolUse,
    Error,
    Aborted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ImagesStopReason {
    Stop,
    Error,
    Aborted,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UserMessage {
    pub content: UserMessageContent,
    pub timestamp: u64,
}

impl UserMessage {
    pub fn text<T: Into<String>>(text: T) -> Self {
        Self {
            content: UserMessageContent::Text(text.into()),
            timestamp: crate::utils::time::now_millis(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AssistantMessage {
    pub content: Vec<AssistantContent>,
    pub api: Api,
    pub provider: ProviderId,
    pub model: String,
    pub response_model: Option<String>,
    pub response_id: Option<String>,
    pub diagnostics: Vec<Value>,
    pub usage: Usage,
    pub stop_reason: StopReason,
    pub error_message: Option<String>,
    pub timestamp: u64,
}

impl AssistantMessage {
    pub fn empty_for(model: &Model) -> Self {
        Self {
            content: Vec::new(),
            api: model.api.clone(),
            provider: model.provider.clone(),
            model: model.id.clone(),
            response_model: None,
            response_id: None,
            diagnostics: Vec::new(),
            usage: Usage::default(),
            stop_reason: StopReason::Stop,
            error_message: None,
            timestamp: crate::utils::time::now_millis(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolResultMessage {
    pub tool_call_id: String,
    pub tool_name: String,
    pub content: Vec<ToolResultContent>,
    pub details: Option<Value>,
    /// Usage from the tool execution itself, if available. Not part of main LLM context accounting.
    pub usage: Option<Usage>,
    /// Names from `Context::tools` that became available after this result.
    pub added_tool_names: Vec<String>,
    pub is_error: bool,
    pub timestamp: u64,
}

fn validate_role(role: Option<&str>, expected: &str) -> std::result::Result<(), String> {
    match role {
        Some(actual) if actual != expected => {
            Err(format!("expected role {expected}, got {actual}"))
        }
        _ => Ok(()),
    }
}

impl Serialize for UserMessage {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state = serializer.serialize_struct("UserMessage", 3)?;
        state.serialize_field("role", "user")?;
        state.serialize_field("content", &self.content)?;
        state.serialize_field("timestamp", &self.timestamp)?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for UserMessage {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct Helper {
            role: Option<String>,
            #[serde(default, deserialize_with = "deserialize_null_default")]
            content: UserMessageContent,
            timestamp: u64,
        }

        let helper = Helper::deserialize(deserializer)?;
        validate_role(helper.role.as_deref(), "user").map_err(serde::de::Error::custom)?;
        Ok(Self {
            content: helper.content,
            timestamp: helper.timestamp,
        })
    }
}

impl Serialize for AssistantMessage {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut field_count = 8;
        if self.response_model.is_some() {
            field_count += 1;
        }
        if self.response_id.is_some() {
            field_count += 1;
        }
        if !self.diagnostics.is_empty() {
            field_count += 1;
        }
        if self.error_message.is_some() {
            field_count += 1;
        }

        let mut state = serializer.serialize_struct("AssistantMessage", field_count)?;
        state.serialize_field("role", "assistant")?;
        state.serialize_field("content", &self.content)?;
        state.serialize_field("api", &self.api)?;
        state.serialize_field("provider", &self.provider)?;
        state.serialize_field("model", &self.model)?;
        if let Some(response_model) = &self.response_model {
            state.serialize_field("responseModel", response_model)?;
        }
        if let Some(response_id) = &self.response_id {
            state.serialize_field("responseId", response_id)?;
        }
        if !self.diagnostics.is_empty() {
            state.serialize_field("diagnostics", &self.diagnostics)?;
        }
        state.serialize_field("usage", &self.usage)?;
        state.serialize_field("stopReason", &self.stop_reason)?;
        if let Some(error_message) = &self.error_message {
            state.serialize_field("errorMessage", error_message)?;
        }
        state.serialize_field("timestamp", &self.timestamp)?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for AssistantMessage {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Helper {
            role: Option<String>,
            #[serde(default, deserialize_with = "deserialize_null_default")]
            content: Vec<AssistantContent>,
            api: Api,
            provider: ProviderId,
            model: String,
            response_model: Option<String>,
            response_id: Option<String>,
            #[serde(default)]
            diagnostics: Vec<Value>,
            usage: Usage,
            stop_reason: StopReason,
            error_message: Option<String>,
            timestamp: u64,
        }

        let helper = Helper::deserialize(deserializer)?;
        validate_role(helper.role.as_deref(), "assistant").map_err(serde::de::Error::custom)?;
        Ok(Self {
            content: helper.content,
            api: helper.api,
            provider: helper.provider,
            model: helper.model,
            response_model: helper.response_model,
            response_id: helper.response_id,
            diagnostics: helper.diagnostics,
            usage: helper.usage,
            stop_reason: helper.stop_reason,
            error_message: helper.error_message,
            timestamp: helper.timestamp,
        })
    }
}

impl Serialize for ToolResultMessage {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut field_count = 6;
        if self.details.is_some() {
            field_count += 1;
        }
        if self.usage.is_some() {
            field_count += 1;
        }
        if !self.added_tool_names.is_empty() {
            field_count += 1;
        }
        let mut state = serializer.serialize_struct("ToolResultMessage", field_count)?;
        state.serialize_field("role", "toolResult")?;
        state.serialize_field("toolCallId", &self.tool_call_id)?;
        state.serialize_field("toolName", &self.tool_name)?;
        state.serialize_field("content", &self.content)?;
        if let Some(details) = &self.details {
            state.serialize_field("details", details)?;
        }
        if let Some(usage) = &self.usage {
            state.serialize_field("usage", usage)?;
        }
        if !self.added_tool_names.is_empty() {
            state.serialize_field("addedToolNames", &self.added_tool_names)?;
        }
        state.serialize_field("isError", &self.is_error)?;
        state.serialize_field("timestamp", &self.timestamp)?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for ToolResultMessage {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase")]
        struct Helper {
            role: Option<String>,
            tool_call_id: String,
            tool_name: String,
            #[serde(default, deserialize_with = "deserialize_null_default")]
            content: Vec<ToolResultContent>,
            details: Option<Value>,
            usage: Option<Usage>,
            #[serde(default)]
            added_tool_names: Vec<String>,
            is_error: bool,
            timestamp: u64,
        }

        let helper = Helper::deserialize(deserializer)?;
        validate_role(helper.role.as_deref(), "toolResult").map_err(serde::de::Error::custom)?;
        Ok(Self {
            tool_call_id: helper.tool_call_id,
            tool_name: helper.tool_name,
            content: helper.content,
            details: helper.details,
            usage: helper.usage,
            added_tool_names: helper.added_tool_names,
            is_error: helper.is_error,
            timestamp: helper.timestamp,
        })
    }
}

fn deserialize_null_default<'de, D, T>(deserializer: D) -> std::result::Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de> + Default,
{
    Option::<T>::deserialize(deserializer).map(Option::unwrap_or_default)
}

#[derive(Debug, Clone, PartialEq)]
pub enum Message {
    User(UserMessage),
    Assistant(AssistantMessage),
    ToolResult(ToolResultMessage),
    Custom(Value),
}

impl Serialize for Message {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            Self::User(message) => message.serialize(serializer),
            Self::Assistant(message) => message.serialize(serializer),
            Self::ToolResult(message) => message.serialize(serializer),
            Self::Custom(value) => {
                let mut value = value.clone();
                match &mut value {
                    Value::Object(object) => {
                        object
                            .entry("role".to_string())
                            .or_insert_with(|| Value::String("custom".to_string()));
                        value.serialize(serializer)
                    }
                    _ => {
                        let mut state = serializer.serialize_struct("CustomMessage", 2)?;
                        state.serialize_field("role", "custom")?;
                        state.serialize_field("value", &value)?;
                        state.end()
                    }
                }
            }
        }
    }
}

impl<'de> Deserialize<'de> for Message {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        let role = value
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| serde::de::Error::custom("missing message role"))?;
        match role {
            "user" => serde_json::from_value(value)
                .map(Self::User)
                .map_err(serde::de::Error::custom),
            "assistant" => serde_json::from_value(value)
                .map(Self::Assistant)
                .map_err(serde::de::Error::custom),
            "toolResult" => serde_json::from_value(value)
                .map(Self::ToolResult)
                .map_err(serde::de::Error::custom),
            "custom" => Ok(Self::Custom(value)),
            _ => Ok(Self::Custom(value)),
        }
    }
}

impl Message {
    pub fn user_text<T: Into<String>>(text: T) -> Self {
        Self::User(UserMessage::text(text))
    }

    pub fn custom(value: Value) -> Self {
        Self::Custom(value)
    }

    pub fn is_llm_message(&self) -> bool {
        matches!(
            self,
            Self::User(_) | Self::Assistant(_) | Self::ToolResult(_)
        )
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ConstrainedSamplingConfig {
    JsonSchema { strict: ConstrainedSamplingStrict },
    Grammar { variants: GrammarVariants },
}

/// A tool's constrained-sampling setting. Pi permits either an explicit
/// `false` opt-out or a constrained-sampling configuration.
#[derive(Debug, Clone, PartialEq)]
pub enum ConstrainedSampling {
    Disabled,
    Config(ConstrainedSamplingConfig),
}

impl From<ConstrainedSamplingConfig> for ConstrainedSampling {
    fn from(config: ConstrainedSamplingConfig) -> Self {
        Self::Config(config)
    }
}

impl Serialize for ConstrainedSampling {
    fn serialize<S>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match self {
            Self::Disabled => serializer.serialize_bool(false),
            Self::Config(config) => config.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ConstrainedSampling {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = Value::deserialize(deserializer)?;
        if value == Value::Bool(false) {
            return Ok(Self::Disabled);
        }
        if value.is_boolean() {
            return Err(de::Error::custom(
                "constrainedSampling only accepts false or a configuration",
            ));
        }
        serde_json::from_value(value)
            .map(Self::Config)
            .map_err(de::Error::custom)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ConstrainedSamplingStrict {
    Prefer,
    Require,
}

/// OpenAI grammar encodings supported by Pi constrained-sampling configs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrammarFormat {
    OpenaiLark,
    OpenaiRegex,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrammarVariants {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub openai_lark: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub openai_regex: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tool {
    pub name: String,
    pub description: String,
    pub parameters: Value,
    #[serde(
        rename = "constrainedSampling",
        skip_serializing_if = "Option::is_none"
    )]
    pub constrained_sampling: Option<ConstrainedSampling>,
}

impl Tool {
    pub fn builder(name: impl Into<String>) -> ToolBuilder {
        ToolBuilder {
            name: name.into(),
            description: None,
            parameters: None,
            constrained_sampling: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ToolBuilder {
    name: String,
    description: Option<String>,
    parameters: Option<Value>,
    constrained_sampling: Option<ConstrainedSampling>,
}

impl ToolBuilder {
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    pub fn parameters(mut self, parameters: Value) -> Self {
        self.parameters = Some(parameters);
        self
    }

    pub fn constrained_sampling(mut self, config: impl Into<ConstrainedSampling>) -> Self {
        self.constrained_sampling = Some(config.into());
        self
    }

    pub fn build(self) -> Result<Tool> {
        let name = self.name.trim().to_string();
        if name.is_empty() {
            return Err(crate::Error::Validation(
                "tool name must not be empty".to_string(),
            ));
        }

        let description = self
            .description
            .map(|description| description.trim().to_string())
            .filter(|description| !description.is_empty())
            .ok_or_else(|| {
                crate::Error::Validation("tool description must not be empty".to_string())
            })?;

        let parameters = self
            .parameters
            .unwrap_or_else(|| serde_json::json!({ "type": "object", "properties": {} }));
        if !parameters.is_object() {
            return Err(crate::Error::Validation(
                "tool parameters must be a JSON object".to_string(),
            ));
        }

        Ok(Tool {
            name,
            description,
            parameters,
            constrained_sampling: self.constrained_sampling,
        })
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Context {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    #[serde(default)]
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<Tool>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImagesContext {
    #[serde(default)]
    pub input: Vec<UserContent>,
}

impl ImagesContext {
    pub fn builder() -> ImagesContextBuilder {
        ImagesContextBuilder::default()
    }
}

#[derive(Debug, Clone, Default)]
pub struct ImagesContextBuilder {
    context: ImagesContext,
}

impl ImagesContextBuilder {
    pub fn text(mut self, text: impl Into<String>) -> Self {
        self.context.input.push(UserContent::text(text));
        self
    }

    pub fn image(mut self, image: ImageContent) -> Self {
        self.context.input.push(UserContent::Image(image));
        self
    }

    pub fn input(mut self, input: impl IntoIterator<Item = UserContent>) -> Self {
        self.context.input.extend(input);
        self
    }

    pub fn build(self) -> ImagesContext {
        self.context
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ImageOutput {
    #[serde(rename = "text")]
    Text(TextContent),
    #[serde(rename = "image")]
    Image(ImageContent),
}

impl ImageOutput {
    pub fn text<T: Into<String>>(text: T) -> Self {
        Self::Text(TextContent {
            text: text.into(),
            text_signature: None,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AssistantImages {
    pub api: Api,
    pub provider: ProviderId,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    #[serde(default)]
    pub output: Vec<ImageOutput>,
    pub usage: Usage,
    pub stop_reason: ImagesStopReason,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error_message: Option<String>,
    pub timestamp: u64,
}

impl AssistantImages {
    pub fn empty_for(model: &Model) -> Self {
        Self {
            api: model.api.clone(),
            provider: model.provider.clone(),
            model: model.id.clone(),
            response_id: None,
            output: Vec::new(),
            usage: Usage::default(),
            stop_reason: ImagesStopReason::Stop,
            error_message: None,
            timestamp: crate::utils::time::now_millis(),
        }
    }
}

impl Context {
    pub fn builder() -> ContextBuilder {
        ContextBuilder::default()
    }
}

#[derive(Debug, Clone, Default)]
pub struct ContextBuilder {
    context: Context,
}

impl ContextBuilder {
    pub fn system_prompt(mut self, system_prompt: impl Into<String>) -> Self {
        self.context.system_prompt = Some(system_prompt.into());
        self
    }

    pub fn message(mut self, message: Message) -> Self {
        self.context.messages.push(message);
        self
    }

    pub fn messages(mut self, messages: impl IntoIterator<Item = Message>) -> Self {
        self.context.messages.extend(messages);
        self
    }

    pub fn tool(mut self, tool: Tool) -> Self {
        self.context.tools.push(tool);
        self
    }

    pub fn tools(mut self, tools: impl IntoIterator<Item = Tool>) -> Self {
        self.context.tools.extend(tools);
        self
    }

    pub fn build(self) -> Context {
        self.context
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelInput {
    Text,
    Image,
    Audio,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelOutput {
    Text,
    Image,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCostRates {
    pub input: f64,
    pub output: f64,
    pub cache_read: f64,
    pub cache_write: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCostTier {
    /// Use this tier for requests whose total input usage exceeds this token
    /// count.
    pub input_tokens_above: u32,
    pub input: f64,
    pub output: f64,
    pub cache_read: f64,
    pub cache_write: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCost {
    pub input: f64,
    pub output: f64,
    pub cache_read: f64,
    pub cache_write: f64,
    /// Request-wide pricing tiers. The highest matching input threshold
    /// applies to the full request.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tiers: Vec<ModelCostTier>,
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Model {
    pub id: String,
    pub name: String,
    pub api: Api,
    pub provider: ProviderId,
    pub base_url: String,
    pub reasoning: bool,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub thinking_level_map: HashMap<String, Option<String>>,
    #[serde(default)]
    pub input: Vec<ModelInput>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub output: Vec<ModelOutput>,
    pub cost: ModelCost,
    pub context_window: u32,
    pub max_tokens: u32,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub headers: HashMap<String, String>,
    #[serde(default)]
    pub compat: ModelCompat,
    #[serde(skip)]
    pub(crate) language_api: Option<Arc<dyn LanguageModelApi>>,
    #[serde(skip)]
    pub(crate) image_api: Option<Arc<dyn crate::provider::ImageModelApi>>,
    #[serde(skip)]
    pub(crate) embedding_api: Option<Arc<dyn EmbeddingModelApi>>,
    #[serde(skip)]
    pub(crate) classifier_api: Option<Arc<dyn crate::provider::ClassifierModelApi>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelRef {
    pub provider_id: ProviderId,
    pub api_id: Api,
    pub id: String,
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("id", &self.id)
            .field("name", &self.name)
            .field("api", &self.api)
            .field("provider", &self.provider)
            .field("base_url", &self.base_url)
            .field("reasoning", &self.reasoning)
            .field("thinking_level_map", &self.thinking_level_map)
            .field("input", &self.input)
            .field("output", &self.output)
            .field("cost", &self.cost)
            .field("context_window", &self.context_window)
            .field("max_tokens", &self.max_tokens)
            .field(
                "headers",
                &(!self.headers.is_empty()).then_some("<redacted>"),
            )
            .field("compat", &self.compat)
            .finish()
    }
}

impl PartialEq for Model {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.name == other.name
            && self.api == other.api
            && self.provider == other.provider
            && self.base_url == other.base_url
            && self.reasoning == other.reasoning
            && self.thinking_level_map == other.thinking_level_map
            && self.input == other.input
            && self.output == other.output
            && self.cost == other.cost
            && self.context_window == other.context_window
            && self.max_tokens == other.max_tokens
            && self.headers == other.headers
            && self.compat == other.compat
    }
}

impl Model {
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn provider_id(&self) -> &str {
        &self.provider
    }

    pub fn api_id(&self) -> &str {
        &self.api
    }

    pub fn model_ref(&self) -> ModelRef {
        ModelRef::from(self)
    }

    pub fn language_api(&self) -> Option<Arc<dyn LanguageModelApi>> {
        self.language_api.clone()
    }

    pub fn image_api(&self) -> Option<Arc<dyn crate::provider::ImageModelApi>> {
        self.image_api.clone()
    }

    pub fn embedding_api(&self) -> Option<Arc<dyn EmbeddingModelApi>> {
        self.embedding_api.clone()
    }

    pub fn classifier_api(&self) -> Option<Arc<dyn crate::provider::ClassifierModelApi>> {
        self.classifier_api.clone()
    }
}

impl From<&Model> for ModelRef {
    fn from(model: &Model) -> Self {
        Self {
            provider_id: model.provider.clone(),
            api_id: model.api.clone(),
            id: model.id.clone(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelCompat {
    #[serde(flatten)]
    pub openai_completions: OpenAICompletionsCompat,
    #[serde(flatten)]
    pub openai_responses: OpenAIResponsesCompat,
    #[serde(flatten)]
    pub anthropic_messages: AnthropicMessagesCompat,
    #[serde(flatten)]
    pub openai_embeddings: OpenAIEmbeddingsCompat,
    #[serde(flatten)]
    pub system_one: SystemOneCompat,
}

/// Compatibility settings for System One classifier APIs. Unset fields are
/// detected from the provider, base URL, and model ID.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SystemOneCompat {
    /// How the service takes classifier images.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_input: Option<SystemOneImageInput>,
    /// Whether requests with images send the `TypeSafe-Danger-Zone-Images:
    /// true` header, which TypeSafe's own API requires for its experimental
    /// image input.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub send_image_opt_in_header: Option<bool>,
}

/// How a System One service takes classifier images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SystemOneImageInput {
    /// TypeSafe's `assets` map (PNG and JPEG), referenced from the state.
    #[serde(rename = "assets")]
    Assets,
    /// Clef's `images` list of data URLs (PNG, JPEG, and WebP, at most four).
    #[serde(rename = "images")]
    Images,
    /// `image_url` parts placed before the state, as OpenRouter expects.
    #[serde(rename = "state-image-urls")]
    StateImageUrls,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenAIEmbeddingsCompat {
    /// How this server takes image and audio embedding inputs. `None` is
    /// `ContentParts`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding_media_format: Option<EmbeddingMediaFormat>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenAICompletionsCompat {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_store: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_developer_role: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_reasoning_effort: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_usage_in_streaming: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens_field: Option<MaxTokensField>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requires_tool_result_name: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requires_assistant_after_tool_result: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requires_thinking_as_text: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requires_reasoning_content_on_assistant_messages: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking_format: Option<OpenAIThinkingFormat>,
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub chat_template_kwargs: HashMap<String, ChatTemplateKwargValue>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub open_router_routing: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vercel_gateway_routing: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zai_tool_stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_strict_mode: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_openai_grammar_tools: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control_format: Option<CacheControlFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub send_session_affinity_headers: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_affinity_format: Option<SessionAffinityFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_long_cache_retention: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub deferred_tools_mode: Option<DeferredToolsMode>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeferredToolsMode {
    Kimi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaxTokensField {
    MaxCompletionTokens,
    MaxTokens,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OpenAIThinkingFormat {
    Openai,
    Openrouter,
    Deepseek,
    Together,
    Zai,
    Qwen,
    QwenChatTemplate,
    ChatTemplate,
    StringThinking,
    AntLing,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ChatTemplateKwargValue {
    String(String),
    Number(serde_json::Number),
    Boolean(bool),
    Null(()),
    Variable(ChatTemplateKwargVariable),
}

impl ChatTemplateKwargValue {
    pub fn from_f64(value: f64) -> Option<Self> {
        serde_json::Number::from_f64(value).map(Self::Number)
    }

    pub fn thinking_enabled() -> Self {
        Self::Variable(ChatTemplateKwargVariable {
            variable: ChatTemplateVariable::ThinkingEnabled,
            omit_when_off: false,
        })
    }

    pub fn thinking_effort(omit_when_off: bool) -> Self {
        Self::Variable(ChatTemplateKwargVariable {
            variable: ChatTemplateVariable::ThinkingEffort,
            omit_when_off,
        })
    }
}

impl From<String> for ChatTemplateKwargValue {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}

impl From<&str> for ChatTemplateKwargValue {
    fn from(value: &str) -> Self {
        Self::String(value.to_string())
    }
}

impl From<bool> for ChatTemplateKwargValue {
    fn from(value: bool) -> Self {
        Self::Boolean(value)
    }
}

macro_rules! impl_chat_template_kwarg_number {
    ($($type:ty),+ $(,)?) => {
        $(
            impl From<$type> for ChatTemplateKwargValue {
                fn from(value: $type) -> Self {
                    Self::Number(value.into())
                }
            }
        )+
    };
}

impl_chat_template_kwarg_number!(i8, i16, i32, i64, u8, u16, u32, u64);

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatTemplateKwargVariable {
    #[serde(rename = "$var")]
    pub variable: ChatTemplateVariable,
    #[serde(default, skip_serializing_if = "is_false")]
    pub omit_when_off: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChatTemplateVariable {
    #[serde(rename = "thinking.enabled")]
    ThinkingEnabled,
    #[serde(rename = "thinking.effort")]
    ThinkingEffort,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CacheControlFormat {
    Anthropic,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct OpenAIResponsesCompat {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_developer_role: Option<bool>,
    /// Legacy compatibility setting. `false` maps to `OpenaiNosession` when
    /// `session_affinity_format` is not explicitly configured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub send_session_id_header: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_affinity_format: Option<SessionAffinityFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_long_cache_retention: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_strict_mode: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_openai_grammar_tools: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_explicit_prompt_cache_mode: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_tool_search: Option<bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AnthropicMessagesCompat {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_eager_tool_input_streaming: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_long_cache_retention: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub send_session_affinity_headers: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_cache_control_on_tools: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_temperature: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub force_adaptive_thinking: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allow_empty_signature: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_strict_tools: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub supports_tool_references: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum AssistantMessageEvent {
    #[serde(rename = "start")]
    Start { partial: AssistantMessage },
    #[serde(rename = "text_start")]
    TextStart {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        partial: AssistantMessage,
    },
    #[serde(rename = "text_delta")]
    TextDelta {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        delta: String,
        partial: AssistantMessage,
    },
    #[serde(rename = "text_end")]
    TextEnd {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        content: String,
        partial: AssistantMessage,
    },
    #[serde(rename = "thinking_start")]
    ThinkingStart {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        partial: AssistantMessage,
    },
    #[serde(rename = "thinking_delta")]
    ThinkingDelta {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        delta: String,
        partial: AssistantMessage,
    },
    #[serde(rename = "thinking_end")]
    ThinkingEnd {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        content: String,
        partial: AssistantMessage,
    },
    #[serde(rename = "toolcall_start")]
    ToolCallStart {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        partial: AssistantMessage,
    },
    #[serde(rename = "toolcall_delta")]
    ToolCallDelta {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        delta: String,
        partial: AssistantMessage,
    },
    #[serde(rename = "toolcall_end")]
    ToolCallEnd {
        #[serde(rename = "contentIndex")]
        content_index: usize,
        #[serde(rename = "toolCall")]
        tool_call: ToolCall,
        partial: AssistantMessage,
    },
    #[serde(rename = "done")]
    Done {
        reason: StopReason,
        message: AssistantMessage,
    },
    #[serde(rename = "error")]
    Error {
        reason: StopReason,
        error: AssistantMessage,
    },
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn embedding_vectors_decode_numbers_and_base64() {
        let floats: EmbeddingVector = serde_json::from_str("[0.25, -1, 3e-2]").unwrap();
        assert_eq!(floats, EmbeddingVector::Float(vec![0.25, -1.0, 0.03]));
        let encoded: EmbeddingVector = serde_json::from_str(r#""AACAPgAAgL8=""#).unwrap();
        assert_eq!(encoded, EmbeddingVector::Base64("AACAPgAAgL8=".to_string()));
        assert!(serde_json::from_str::<EmbeddingVector>(r#"["x"]"#).is_err());
        assert!(serde_json::from_str::<EmbeddingVector>("{}").is_err());
        // Inside a caller's untagged type, which buffers the vector first.
        #[derive(Debug, Deserialize)]
        #[serde(untagged)]
        enum Wrapped {
            Vector { embedding: EmbeddingVector },
        }
        let Wrapped::Vector { embedding } =
            serde_json::from_str(r#"{"embedding": [0.5, 1]}"#).unwrap();
        assert_eq!(embedding, EmbeddingVector::Float(vec![0.5, 1.0]));
        // Inside a larger response, as a provider's `data[].embedding`.
        let nested: Vec<EmbeddingVector> =
            serde_json::from_value(json!([[0.5, 1], "AACAPgAAgL8="])).unwrap();
        assert_eq!(nested[0], EmbeddingVector::Float(vec![0.5, 1.0]));

        let batch = EmbeddingBatch {
            embeddings: vec![floats, encoded],
            model: "m".to_string(),
            usage: None,
        };
        assert_eq!(
            batch.vectors().unwrap(),
            vec![vec![0.25, -1.0, 0.03], vec![0.25, -1.0]]
        );
        assert!(
            EmbeddingVector::Base64("AAA=".to_string())
                .to_f32()
                .is_err()
        );
        assert!(
            EmbeddingVector::Base64("not base64!".to_string())
                .to_f32()
                .is_err()
        );
    }

    fn assistant_message() -> AssistantMessage {
        AssistantMessage {
            content: vec![AssistantContent::Text(TextContent {
                text: "hello".to_string(),
                text_signature: None,
            })],
            api: "openai-responses".to_string(),
            provider: "openai".to_string(),
            model: "gpt-5.5".to_string(),
            response_model: None,
            response_id: None,
            diagnostics: Vec::new(),
            usage: Usage::default(),
            stop_reason: StopReason::Stop,
            error_message: None,
            timestamp: 123,
        }
    }

    #[test]
    fn bare_messages_serialize_with_upstream_roles() {
        assert_eq!(
            serde_json::to_value(UserMessage {
                content: UserMessageContent::Text("hi".to_string()),
                timestamp: 1,
            })
            .unwrap()["role"],
            json!("user")
        );
        assert_eq!(
            serde_json::to_value(assistant_message()).unwrap()["role"],
            json!("assistant")
        );
        assert_eq!(
            serde_json::to_value(ToolResultMessage {
                tool_call_id: "call_1".to_string(),
                tool_name: "read".to_string(),
                content: vec![ToolResultContent::text("done")],
                details: None,
                usage: None,
                added_tool_names: Vec::new(),
                is_error: false,
                timestamp: 2,
            })
            .unwrap()["role"],
            json!("toolResult")
        );
    }

    #[test]
    fn assistant_events_include_role_in_nested_messages() {
        let message = assistant_message();
        let event = AssistantMessageEvent::Done {
            reason: StopReason::Stop,
            message,
        };
        let value = serde_json::to_value(event).unwrap();

        assert_eq!(value["type"], json!("done"));
        assert_eq!(value["message"]["role"], json!("assistant"));
    }

    #[test]
    fn context_builder_collects_system_messages_and_tools() {
        let tool = Tool {
            name: "lookup".to_string(),
            description: "Lookup a value.".to_string(),
            parameters: json!({ "type": "object" }),
            constrained_sampling: None,
        };
        let context = Context::builder()
            .system_prompt("You are concise.")
            .message(Message::user_text("hi"))
            .tool(tool.clone())
            .build();

        assert_eq!(context.system_prompt.as_deref(), Some("You are concise."));
        assert_eq!(context.messages, vec![Message::user_text("hi")]);
        assert_eq!(context.tools, vec![tool]);
    }

    #[test]
    fn tool_builder_creates_tool_with_parameters() {
        let tool = Tool::builder("lookup")
            .description("Lookup a value.")
            .parameters(json!({
                "type": "object",
                "properties": {
                    "key": { "type": "string" }
                },
                "required": ["key"]
            }))
            .build()
            .expect("tool");

        assert_eq!(tool.name, "lookup");
        assert_eq!(tool.description, "Lookup a value.");
        assert_eq!(tool.parameters["type"], json!("object"));
    }

    #[test]
    fn tool_builder_defaults_to_empty_object_schema() {
        let tool = Tool::builder("ping")
            .description("Ping the tool.")
            .build()
            .expect("tool");

        assert_eq!(
            tool.parameters,
            json!({ "type": "object", "properties": {} })
        );
    }

    #[test]
    fn constrained_sampling_matches_pi_wire_format() {
        let disabled: ConstrainedSampling = serde_json::from_value(json!(false)).unwrap();
        assert_eq!(disabled, ConstrainedSampling::Disabled);

        let tool = Tool::builder("apply_patch")
            .description("Apply a patch.")
            .parameters(json!({
                "type": "object",
                "properties": { "input": { "type": "string" } },
                "required": ["input"]
            }))
            .constrained_sampling(ConstrainedSamplingConfig::Grammar {
                variants: GrammarVariants {
                    openai_lark: Some("start: /.+/s".to_string()),
                    openai_regex: None,
                },
            })
            .build()
            .unwrap();
        let value = serde_json::to_value(&tool).unwrap();

        assert_eq!(
            value["constrainedSampling"],
            json!({
                "type": "grammar",
                "variants": { "openai_lark": "start: /.+/s" }
            })
        );
        assert_eq!(serde_json::from_value::<Tool>(value).unwrap(), tool);
    }

    #[test]
    fn tool_builder_validates_required_fields() {
        assert!(Tool::builder("").description("desc").build().is_err());
        assert!(Tool::builder("lookup").build().is_err());
        assert!(
            Tool::builder("lookup")
                .description("desc")
                .parameters(json!("not an object"))
                .build()
                .is_err()
        );
    }

    #[test]
    fn context_messages_round_trip_with_roles() {
        let context = Context {
            messages: vec![
                Message::user_text("hi"),
                Message::Assistant(assistant_message()),
                Message::ToolResult(ToolResultMessage {
                    tool_call_id: "call_1".to_string(),
                    tool_name: "read".to_string(),
                    content: vec![ToolResultContent::text("done")],
                    details: None,
                    usage: None,
                    added_tool_names: Vec::new(),
                    is_error: false,
                    timestamp: 2,
                }),
            ],
            ..Default::default()
        };
        let value = serde_json::to_value(&context).unwrap();
        let restored: Context = serde_json::from_value(value.clone()).unwrap();

        assert_eq!(value["messages"][0]["role"], json!("user"));
        assert_eq!(value["messages"][1]["role"], json!("assistant"));
        assert_eq!(value["messages"][2]["role"], json!("toolResult"));
        assert_eq!(restored, context);
    }

    #[test]
    fn model_ref_serializes_provider_api_and_model_id() {
        let model = Model {
            id: "gpt-5.5".to_string(),
            api: "openai-responses".to_string(),
            provider: "openai".to_string(),
            ..Model::default()
        };

        assert_eq!(
            serde_json::to_value(model.model_ref()).unwrap(),
            json!({
                "providerId": "openai",
                "apiId": "openai-responses",
                "id": "gpt-5.5"
            })
        );
    }

    #[test]
    fn deserializes_null_or_missing_message_content_as_empty() {
        let messages: Vec<Message> = serde_json::from_value(json!([
            {
                "role": "user",
                "content": null,
                "timestamp": 1
            },
            {
                "role": "assistant",
                "content": null,
                "api": "openai-completions",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "usage": {
                    "input": 0,
                    "output": 0,
                    "cacheRead": 0,
                    "cacheWrite": 0,
                    "totalTokens": 0,
                    "cost": {
                        "input": 0.0,
                        "output": 0.0,
                        "cacheRead": 0.0,
                        "cacheWrite": 0.0,
                        "total": 0.0
                    }
                },
                "stopReason": "stop",
                "timestamp": 2
            },
            {
                "role": "toolResult",
                "toolCallId": "call_1",
                "toolName": "web_search",
                "isError": false,
                "timestamp": 3
            }
        ]))
        .expect("lax messages deserialize");

        assert_eq!(
            messages,
            vec![
                Message::User(UserMessage {
                    content: UserMessageContent::Parts(Vec::new()),
                    timestamp: 1,
                }),
                Message::Assistant(AssistantMessage {
                    content: Vec::new(),
                    api: "openai-completions".to_string(),
                    provider: "openai".to_string(),
                    model: "gpt-4o-mini".to_string(),
                    response_model: None,
                    response_id: None,
                    diagnostics: Vec::new(),
                    usage: Usage::default(),
                    stop_reason: StopReason::Stop,
                    error_message: None,
                    timestamp: 2,
                }),
                Message::ToolResult(ToolResultMessage {
                    tool_call_id: "call_1".to_string(),
                    tool_name: "web_search".to_string(),
                    content: Vec::new(),
                    details: None,
                    usage: None,
                    added_tool_names: Vec::new(),
                    is_error: false,
                    timestamp: 3,
                }),
            ]
        );
    }

    #[test]
    fn max_thinking_level_round_trips() {
        assert_eq!(
            serde_json::to_value(ThinkingLevel::Max).unwrap(),
            json!("max")
        );
        assert_eq!(
            serde_json::from_value::<ThinkingLevel>(json!("max")).unwrap(),
            ThinkingLevel::Max
        );
        assert_eq!(
            serde_json::to_value(ModelThinkingLevel::Max).unwrap(),
            json!("max")
        );
        assert_eq!(
            serde_json::from_value::<ModelThinkingLevel>(json!("max")).unwrap(),
            ModelThinkingLevel::Max
        );
        assert_eq!(
            ModelThinkingLevel::parse("max"),
            Some(ModelThinkingLevel::Max)
        );
    }

    #[test]
    fn session_affinity_formats_and_legacy_responses_setting_round_trip() {
        for (format, serialized) in [
            (SessionAffinityFormat::Openai, "openai"),
            (SessionAffinityFormat::OpenaiNosession, "openai-nosession"),
            (SessionAffinityFormat::Openrouter, "openrouter"),
        ] {
            assert_eq!(serde_json::to_value(format).unwrap(), json!(serialized));
            assert_eq!(
                serde_json::from_value::<SessionAffinityFormat>(json!(serialized)).unwrap(),
                format
            );
        }

        let completions = OpenAICompletionsCompat {
            session_affinity_format: Some(SessionAffinityFormat::OpenaiNosession),
            ..Default::default()
        };
        assert_eq!(
            serde_json::to_value(completions).unwrap()["sessionAffinityFormat"],
            json!("openai-nosession")
        );

        let legacy: OpenAIResponsesCompat =
            serde_json::from_value(json!({ "sendSessionIdHeader": false })).unwrap();
        assert_eq!(legacy.send_session_id_header, Some(false));
        assert_eq!(
            serde_json::to_value(legacy).unwrap(),
            json!({ "sendSessionIdHeader": false })
        );

        let responses = OpenAIResponsesCompat {
            supports_developer_role: Some(false),
            session_affinity_format: Some(SessionAffinityFormat::Openrouter),
            supports_long_cache_retention: Some(false),
            supports_explicit_prompt_cache_mode: Some(true),
            ..Default::default()
        };
        let serialized = serde_json::to_value(&responses).unwrap();
        assert_eq!(serialized["supportsDeveloperRole"], json!(false));
        assert_eq!(serialized["sessionAffinityFormat"], json!("openrouter"));
        assert_eq!(serialized["supportsLongCacheRetention"], json!(false));
        assert_eq!(serialized["supportsExplicitPromptCacheMode"], json!(true));
        assert_eq!(
            serde_json::from_value::<OpenAIResponsesCompat>(serialized).unwrap(),
            responses
        );

        let headers: ProviderHeaders = [
            ("x-keep".to_string(), Some("value".to_string())),
            ("x-remove".to_string(), None),
        ]
        .into_iter()
        .collect();
        assert_eq!(
            serde_json::to_value(headers).unwrap(),
            json!({ "x-keep": "value", "x-remove": null })
        );
    }

    #[test]
    fn usage_optional_breakdowns_and_cost_tiers_round_trip() {
        let usage = Usage {
            output: 20,
            cache_write: 10,
            cache_write_1h: Some(4),
            reasoning: Some(7),
            ..Default::default()
        };
        let serialized_usage = serde_json::to_value(&usage).unwrap();
        assert_eq!(serialized_usage["cacheWrite1h"], json!(4));
        assert_eq!(serialized_usage["reasoning"], json!(7));
        assert_eq!(
            serde_json::from_value::<Usage>(serialized_usage).unwrap(),
            usage
        );
        let empty_usage = serde_json::to_value(Usage::default()).unwrap();
        assert!(empty_usage.get("cacheWrite1h").is_none());
        assert!(empty_usage.get("reasoning").is_none());

        let cost = ModelCost {
            input: 5.0,
            output: 30.0,
            cache_read: 0.5,
            cache_write: 6.25,
            tiers: vec![ModelCostTier {
                input_tokens_above: 272_000,
                input: 10.0,
                output: 45.0,
                cache_read: 1.0,
                cache_write: 12.5,
            }],
        };
        let serialized_cost = serde_json::to_value(&cost).unwrap();
        assert_eq!(serialized_cost["tiers"][0]["inputTokensAbove"], 272_000);
        assert_eq!(
            serde_json::from_value::<ModelCost>(serialized_cost).unwrap(),
            cost
        );
    }

    #[test]
    fn chat_template_compat_round_trips() {
        let compat = OpenAICompletionsCompat {
            thinking_format: Some(OpenAIThinkingFormat::ChatTemplate),
            chat_template_kwargs: [
                (
                    "enabled".to_string(),
                    ChatTemplateKwargValue::thinking_enabled(),
                ),
                (
                    "effort".to_string(),
                    ChatTemplateKwargValue::thinking_effort(true),
                ),
                ("preserve".to_string(), true.into()),
                (
                    "temperature".to_string(),
                    ChatTemplateKwargValue::from_f64(0.5).unwrap(),
                ),
                ("sentinel".to_string(), ChatTemplateKwargValue::Null(())),
            ]
            .into_iter()
            .collect(),
            ..Default::default()
        };
        let value = serde_json::to_value(&compat).unwrap();
        let restored: OpenAICompletionsCompat = serde_json::from_value(value.clone()).unwrap();

        assert_eq!(value["thinkingFormat"], json!("chat-template"));
        assert_eq!(
            value["chatTemplateKwargs"]["enabled"],
            json!({ "$var": "thinking.enabled" })
        );
        assert_eq!(
            value["chatTemplateKwargs"]["effort"],
            json!({ "$var": "thinking.effort", "omitWhenOff": true })
        );
        assert_eq!(value["chatTemplateKwargs"]["temperature"], json!(0.5));
        assert_eq!(value["chatTemplateKwargs"]["sentinel"], Value::Null);
        assert_eq!(restored, compat);
    }

    #[test]
    fn anthropic_temperature_compat_round_trips() {
        let compat = AnthropicMessagesCompat {
            supports_temperature: Some(false),
            ..Default::default()
        };

        let value = serde_json::to_value(&compat).unwrap();
        let restored: AnthropicMessagesCompat = serde_json::from_value(value.clone()).unwrap();

        assert_eq!(value["supportsTemperature"], json!(false));
        assert_eq!(restored, compat);
    }

    #[test]
    fn deferred_tool_metadata_round_trips() {
        let message = ToolResultMessage {
            tool_call_id: "call_1".to_string(),
            tool_name: "base_tool".to_string(),
            content: vec![ToolResultContent::text("done")],
            details: None,
            usage: None,
            added_tool_names: vec!["late_tool".to_string()],
            is_error: false,
            timestamp: 3,
        };
        let value = serde_json::to_value(&message).unwrap();
        assert_eq!(value["addedToolNames"], json!(["late_tool"]));
        assert_eq!(
            serde_json::from_value::<ToolResultMessage>(value).unwrap(),
            message
        );

        let compat = ModelCompat {
            openai_completions: OpenAICompletionsCompat {
                deferred_tools_mode: Some(DeferredToolsMode::Kimi),
                ..Default::default()
            },
            openai_responses: OpenAIResponsesCompat {
                supports_tool_search: Some(true),
                ..Default::default()
            },
            anthropic_messages: AnthropicMessagesCompat {
                supports_tool_references: Some(true),
                ..Default::default()
            },
            openai_embeddings: OpenAIEmbeddingsCompat::default(),
            system_one: SystemOneCompat {
                image_input: Some(SystemOneImageInput::StateImageUrls),
                send_image_opt_in_header: Some(false),
            },
        };
        let value = serde_json::to_value(&compat).unwrap();
        assert_eq!(value["imageInput"], json!("state-image-urls"));
        assert_eq!(value["sendImageOptInHeader"], json!(false));
        assert_eq!(value["deferredToolsMode"], json!("kimi"));
        assert_eq!(value["supportsToolSearch"], json!(true));
        assert_eq!(value["supportsToolReferences"], json!(true));
        assert_eq!(
            serde_json::from_value::<ModelCompat>(value).unwrap(),
            compat
        );
    }

    #[test]
    fn tool_result_usage_round_trips() {
        let message = ToolResultMessage {
            tool_call_id: "call_1".to_string(),
            tool_name: "llm_tool".to_string(),
            content: vec![ToolResultContent::text("done")],
            details: None,
            usage: Some(Usage {
                input: 1,
                output: 2,
                cache_read: 3,
                cache_write: 4,
                total_tokens: 10,
                cost: UsageCost {
                    input: 0.1,
                    output: 0.2,
                    cache_read: 0.3,
                    cache_write: 0.4,
                    total: 1.0,
                },
                ..Default::default()
            }),
            added_tool_names: Vec::new(),
            is_error: false,
            timestamp: 3,
        };
        let value = serde_json::to_value(&message).unwrap();

        assert_eq!(
            value["usage"],
            serde_json::to_value(&message.usage).unwrap()
        );
        assert_eq!(
            serde_json::from_value::<ToolResultMessage>(value).unwrap(),
            message
        );
    }

    #[test]
    fn chat_template_float_values_reject_non_finite_numbers() {
        assert!(ChatTemplateKwargValue::from_f64(f64::NAN).is_none());
        assert!(ChatTemplateKwargValue::from_f64(f64::INFINITY).is_none());
    }
}

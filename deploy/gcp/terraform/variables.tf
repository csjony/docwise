variable "project_id" {
  type        = string
  description = "GCP project to deploy into."
}

variable "region" {
  type        = string
  default     = "europe-west1"
  description = "Region for Cloud Run and Artifact Registry."
}

variable "image" {
  type        = string
  default     = ""
  description = "Image to start the services with. Leave empty on the first apply, before there is one."
}

variable "tracing" {
  type        = bool
  default     = false
  description = "Trace with Langfuse; needs values in the two docwise-langfuse secrets."
}

variable "postgres" {
  type        = bool
  default     = false
  description = "Keep conversations in PostgreSQL; needs its address in the docwise-database-url secret."
}

variable "chat_model" {
  type        = string
  default     = "anthropic:claude-opus-5-5"
  description = "Model string for langchain init_chat_model, e.g. google_vertexai:gemini-2.5-pro."
}

variable "max_instances" {
  type        = number
  default     = 5
  description = "Upper bound on API instances, which caps model spend under load. One without postgres."
}

variable "public_ui" {
  type        = bool
  default     = false
  description = "Let anyone open the Streamlit screen. Keep false and use IAP for internal docs."
}

# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

variable "gcp_project_id" { type = string }
variable "gcp_region" { type = string }
variable "environment" { type = string }


variable "firebase_site_id" {
  type        = string
  description = "The site ID for the Firebase Hosting site. Must be unique across all Firebase projects."
  default     = ""
}

variable "frontend_url" {
  type        = string
  description = "The specific frontend URL allowed for CORS on the storage bucket and backend."
  default     = ""
}

# Backend specific variables
variable "backend_service_name" { type = string }
variable "backend_custom_audiences" { type = list(string) }
variable "be_env_vars" { type = map(map(string)) }

variable "be_build_substitutions" {
  type        = map(string)
  description = "A map of substitution variables for the backend Cloud Build trigger."
  default     = {}
}

# Frontend specific variables
variable "frontend_service_name" { type = string }
variable "frontend_custom_audiences" { type = list(string) }

variable "fe_build_substitutions" {
  type        = map(string)
  description = "A map of substitution variables for the frontend Cloud Build trigger."
  default     = {}
}

# Common GitHub variables
variable "github_conn_name" { type = string }
variable "github_repo_owner" { type = string }
variable "github_repo_name" { type = string }
variable "github_branch_name" { type = string }

variable "be_cpu" {
  type    = string
  default = "2000m"
}

variable "be_memory" {
  type    = string
  default = "2048Mi"
}

variable "fe_cpu" {
  type    = string
  default = "2000m"
}

variable "fe_memory" {
  type    = string
  default = "2048Mi"
}

variable "frontend_secrets" {
  type        = list(string)
  description = "A list of secret names required by the frontend build."
  default     = []
}

variable "backend_secrets" {
  type        = list(string)
  description = "A list of secret names required by the backend build."
  default     = []
}

variable "backend_runtime_secrets" {
  type        = map(string)
  description = "Secrets to mount in the backend container at runtime."
  default     = {}
}

variable "cloud_run_sa_email" {
  type        = string
  description = "Optional override for the Cloud Run service account email. If empty, wired directly from module.backend_service.run_sa_email."
  default     = ""
}

variable "backend_iap_enabled" {
  type        = bool
  description = "Enable direct IAP on the backend Cloud Run service."
  default     = false
}

variable "backend_iap_accessors" {
  type        = list(string)
  description = "List of IAM principals (users, groups, domains) granted roles/iap.httpsResourceAccessor."
  default     = []
}

variable "backend_authorized_invokers" {
  type        = list(string)
  description = "List of corporate identities granted roles/run.invoker."
  default     = []
}

variable "backend_authorized_users" {
  type        = list(string)
  description = "List of corporate identities granted roles/run.invoker and IAP access (alias for backend_authorized_invokers)."
  default     = []
}

variable "backend_ingress" {
  type        = string
  description = "Ingress settings for the backend Cloud Run service."
  default     = "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER"
}

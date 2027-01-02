terraform {
  required_version = ">= 1.6"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 7.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  # Cloud Run can't start a service whose image or secret values don't exist yet, so the first apply
  # (no image) makes the registry and empty secrets, and the second the services.
  services = var.image == "" ? 0 : 1
  # Secrets the API reads. Values are added outside Terraform:
  #   printf '%s' "$KEY" | gcloud secrets versions add docwise-anthropic-api-key --data-file=-
  api_secrets = merge(
    {
      ANTHROPIC_API_KEY = "docwise-anthropic-api-key"
      DOCWISE_API_KEYS  = "docwise-api-keys"
    },
    var.tracing ? {
      LANGFUSE_PUBLIC_KEY = "docwise-langfuse-public-key"
      LANGFUSE_SECRET_KEY = "docwise-langfuse-secret-key"
    } : {},
    var.postgres ? { DOCWISE_DATABASE_URL = "docwise-database-url" } : {},
  )
}

resource "google_project_service" "apis" {
  for_each           = toset(["run.googleapis.com", "artifactregistry.googleapis.com", "secretmanager.googleapis.com", "cloudbuild.googleapis.com"])
  service            = each.value
  disable_on_destroy = false
}

resource "google_artifact_registry_repository" "docwise" {
  location      = var.region
  repository_id = "docwise"
  format        = "DOCKER"
  cleanup_policies {
    id     = "keep-recent"
    action = "KEEP"
    most_recent_versions {
      keep_count = 10
    }
  }
  depends_on = [google_project_service.apis]
}

resource "google_service_account" "docwise" {
  account_id   = "docwise-run"
  display_name = "Docwise Cloud Run services"
}

resource "google_secret_manager_secret" "secrets" {
  for_each  = toset(concat(values(local.api_secrets), ["docwise-ui-api-key"]))
  secret_id = each.value
  replication {
    auto {}
  }
  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret_iam_member" "runtime_access" {
  for_each  = google_secret_manager_secret.secrets
  secret_id = each.value.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.docwise.email}"
}

resource "google_cloud_run_v2_service" "api" {
  count               = local.services
  name                = "docwise-api"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false

  template {
    service_account = google_service_account.docwise.email
    scaling {
      min_instance_count = 0
      # Without a database each instance knows only its own conversations, so there is one.
      max_instance_count = var.postgres ? var.max_instances : 1
    }
    containers {
      image = var.image
      ports {
        container_port = 8080
      }
      resources {
        limits = { cpu = "1", memory = "1Gi" }
      }
      env {
        name  = "DOCWISE_CHAT_MODEL"
        value = var.chat_model
      }
      dynamic "env" {
        for_each = local.api_secrets
        content {
          name = env.key
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.secrets[env.value].secret_id
              version = "latest"
            }
          }
        }
      }
      startup_probe {
        http_get {
          path = "/healthz"
        }
      }
    }
  }
  # Cloud Build rolls out new images; the next apply must not put the old one back.
  lifecycle {
    ignore_changes = [template[0].containers[0].image, client, client_version]
  }
  depends_on = [google_secret_manager_secret_iam_member.runtime_access]
}

resource "google_cloud_run_v2_service" "ui" {
  count               = local.services
  name                = "docwise-ui"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false

  template {
    service_account = google_service_account.docwise.email
    scaling {
      min_instance_count = 0
      max_instance_count = 2
    }
    containers {
      image   = var.image
      command = ["sh", "-c", "streamlit run app/streamlit_app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true"]
      ports {
        container_port = 8080
      }
      env {
        name  = "DOCWISE_API_URL"
        value = google_cloud_run_v2_service.api[0].uri
      }
      env {
        name = "DOCWISE_UI_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.secrets["docwise-ui-api-key"].secret_id
            version = "latest"
          }
        }
      }
    }
  }
  lifecycle {
    ignore_changes = [template[0].containers[0].image, client, client_version]
  }
  depends_on = [google_secret_manager_secret_iam_member.runtime_access]
}

# The API is protected by API keys; the UI is public only when you say so.
resource "google_cloud_run_v2_service_iam_member" "api_public" {
  count    = local.services
  name     = google_cloud_run_v2_service.api[0].name
  location = var.region
  role     = "roles/run.invoker"
  member   = "allUsers"
}

resource "google_cloud_run_v2_service_iam_member" "ui_public" {
  count    = var.public_ui ? local.services : 0
  name     = google_cloud_run_v2_service.ui[0].name
  location = var.region
  role     = "roles/run.invoker"
  member   = "allUsers"
}

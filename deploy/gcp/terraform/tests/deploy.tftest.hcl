# Runs against a pretend Google provider: no account, nothing created.
mock_provider "google" {}

variables {
  project_id = "test-project"
}

run "first_apply_needs_no_image_and_no_secret_values" {
  assert {
    condition     = length(google_cloud_run_v2_service.api) == 0 && length(google_cloud_run_v2_service.ui) == 0
    error_message = "services can't start before there is an image"
  }
  assert {
    condition     = toset(keys(google_secret_manager_secret.secrets)) == toset(["docwise-anthropic-api-key", "docwise-api-keys", "docwise-ui-api-key"])
    error_message = "only the secrets in use are asked for"
  }
}

run "services_with_an_image" {
  variables {
    image = "europe-west1-docker.pkg.dev/test-project/docwise/docwise:1"
  }
  assert {
    condition     = google_cloud_run_v2_service.api[0].template[0].scaling[0].max_instance_count == 1
    error_message = "without a database, a second instance would not know the first one's conversations"
  }
  assert {
    condition     = length(google_cloud_run_v2_service_iam_member.ui_public) == 0
    error_message = "the chat screen stays private unless asked for"
  }
}

run "more_instances_with_postgres" {
  variables {
    image    = "europe-west1-docker.pkg.dev/test-project/docwise/docwise:1"
    postgres = true
    tracing  = true
  }
  assert {
    condition     = google_cloud_run_v2_service.api[0].template[0].scaling[0].max_instance_count == var.max_instances
    error_message = "conversations are shared, so the API may grow"
  }
  assert {
    condition     = contains([for e in google_cloud_run_v2_service.api[0].template[0].containers[0].env : e.name], "DOCWISE_DATABASE_URL")
    error_message = "the API must be told where the database is"
  }
}

output "api_url" {
  value = one(google_cloud_run_v2_service.api[*].uri)
}

output "ui_url" {
  value = one(google_cloud_run_v2_service.ui[*].uri)
}

output "image_repository" {
  value = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.docwise.repository_id}"
}

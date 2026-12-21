# Deploying to production

## Before you deploy
Every change needs one approving code review and a green CI run.
Database migrations must be backward compatible with the version currently running.

## Deploy windows
Deploys run Monday to Thursday between 09:00 and 16:00 UTC.
There are no deploys on Fridays or on the day before a public holiday, except fixes for SEV1 or SEV2 incidents.

## Rolling back
Roll back first and investigate second. Use the rollback button in the deploy tool; it restores the previous release within about two minutes.
Feature flags are the preferred way to turn off a broken feature without a rollback.

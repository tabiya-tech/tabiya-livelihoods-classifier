# Security Policy

The Tabiya Livelihoods Classifier team and community take security bugs in this repository seriously. We appreciate your efforts to disclose your findings in a coordinated way, and will make every effort to acknowledge your contributions.

## Reporting a Vulnerability

**Please don't report security vulnerabilities through public GitHub issues, pull requests, or discussions.**

Email [hi@tabiya.org](mailto:hi@tabiya.org) instead, with a subject line starting with `Security:`.

Include as much of the following as you can:

- **What is affected:** the part of the classifier (for example `backend/classify`, `backend/classify_v2`, `backend/ner`, `backend/nel`, `backend/nel_v2`, `backend/shared`, the `app/` dashboard, the `docs/` site, or the `iac/` infrastructure code) and the commit you tested.
- **The type of issue:** for example authentication or API key bypass, Firebase JWT validation issue, exposure of secrets or user data, injection, or privilege escalation in Cloud Run / API Gateway IAM configuration.
- **How to reproduce it:** steps or a proof of concept.
- **The impact:** what an attacker could do with it.
- **A suggested fix**, if you have one.

Don't include real personal data, API keys, or tokens in your report. If you came across any, describe what kind of data it was rather than sending it.

## What to Expect

- We'll confirm we've received your report within **3 business days**.
- We'll send you a first assessment within **10 business days**, and keep you updated while we work on a fix.
- We'll tell you when the issue is fixed and agree on a disclosure date with you. Please don't disclose the issue publicly before then.
- We'd like to credit you when we disclose the issue. Tell us if you'd rather stay anonymous.

## Scope

**In scope:** the code and configuration in this repository, including the backend microservices (`ner`, `nel`, `nel_v2`, `classify`, `classify_v2`, `shared`), the web dashboard (`app/`), the documentation site (`docs/`), the training and evaluation code, the Pulumi infrastructure code (`iac/`), and the Docker setup.

**Out of scope:**

- **Deployments run by other operators.** If the problem is in an operator's own configuration, contact that operator. If it's in the code here, report it to us.
- **Third-party services** such as Google Cloud, Firebase, MongoDB Atlas, HuggingFace, and AWS Route 53. Report those to the provider.
- **Known vulnerabilities in dependencies.** Report those to the dependency's maintainers. If this repository uses a dependency in a way that makes it exploitable, do report that to us.
- **Model prediction errors** (missed entities, incorrect taxonomy links, or low confidence scores) that have no security impact. Open a regular [issue](https://github.com/tabiya-tech/tabiya-livelihoods-classifier/issues) for those.
- Denial-of-service attacks, social engineering, and physical attacks.

## Testing Guidelines

- Test against your own local instance. The [README](README.md#installation) and `docker-compose.yml` show how to run the services locally. Don't test against deployments you don't operate.
- Don't access, change, or delete other people's data. If you get access to personal data or credentials by accident, stop, don't keep it, and tell us in your report.
- Don't run load tests or automated scans against live services.

## Supported Versions

Tabiya Livelihoods Classifier doesn't publish versioned releases. We fix security issues on the `main` branch. If you run your own deployment, keep it up to date with `main` to get security fixes.

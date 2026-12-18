"""Cloud Run services: NER, NEL, Classify.

NER can optionally run on GPU (L4). NEL and Classify use CPU.
All services are internal-only except via the API Gateway.

NEL v2, Classify and Classify v2 send all outbound traffic through a Cloud NAT, so
external services (such as MongoDB Atlas) see one static IP (see static_egress.py).
"""

from typing import Optional

import pulumi
import pulumi_gcp as gcp

from static_egress import StaticEgress


def _env_vars_when_set(values: dict[str, str]) -> list[gcp.cloudrunv2.ServiceTemplateContainerEnvArgs]:
    """Env vars for the values that are set; an empty value leaves the service's own default."""
    return [
        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(name=name, value=value)
        for name, value in values.items()
        if value
    ]


def create_cloud_run_services(
    project: str,
    region: str,
    service_accounts: dict,
    ner_image: str,
    nel_image: str,
    classify_image: str,
    nel_v2_image: str,
    classify_v2_image: str,
    hf_token_secret: gcp.secretmanager.Secret,
    mongodb_uri_secret: gcp.secretmanager.Secret,
    taxonomy_mongodb_uri_secret: gcp.secretmanager.Secret,
    mongodb_db_name: str,
    taxonomy_mongodb_db_name: str,
    firebase_project_id: str,
    managed_service: str,
    taxonomy_api_base_url: str,
    default_nel_model_id: str,
    default_taxonomy_model_id: str,
    app_origin: str,
    gateway_base_url: str,
    vertex_api_region: str = "us-central1",
    env: str = "dev",
    target_language: str = "en",
    ner_model_es: str = "",
    taxonomy_model_id_es: str = "",
    nel_v2_model_id_es: str = "",
    egress: Optional[StaticEgress] = None,
):
    # Only NEL v2, Classify and Classify v2 are attached to the NAT.
    egress_vpc_access = egress.vpc_access if egress else None
    egress_opts = pulumi.ResourceOptions(depends_on=egress.dependencies) if egress else None

    ner_sa = service_accounts["ner_sa"]
    nel_sa = service_accounts["nel_sa"]
    classify_sa = service_accounts["classify_sa"]
    nel_v2_sa = service_accounts["nel_v2_sa"]
    classify_v2_sa = service_accounts["classify_v2_sa"]

    # ── NER service ───────────────────────────────────────────────────────────
    ner = gcp.cloudrunv2.Service(
        "ner-service",
        project=project,
        location=region,
        name="ner-service",
        ingress="INGRESS_TRAFFIC_ALL",
        template=gcp.cloudrunv2.ServiceTemplateArgs(
            service_account=ner_sa.email,
            scaling=gcp.cloudrunv2.ServiceTemplateScalingArgs(
                min_instance_count=0,
                max_instance_count=3,
            ),
            containers=[
                gcp.cloudrunv2.ServiceTemplateContainerArgs(
                    image=ner_image,
                    ports=[gcp.cloudrunv2.ServiceTemplateContainerPortArgs(container_port=5002)],
                    resources=gcp.cloudrunv2.ServiceTemplateContainerResourcesArgs(
                        limits={"cpu": "2", "memory": "4Gi"},
                        # Uncomment to enable GPU (requires GPU quota):
                        # limits={"cpu": "8", "memory": "32Gi", "nvidia.com/gpu": "1"},
                        startup_cpu_boost=True,
                    ),
                    envs=[
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="HF_TOKEN",
                            value_source=gcp.cloudrunv2.ServiceTemplateContainerEnvValueSourceArgs(
                                secret_key_ref=gcp.cloudrunv2.ServiceTemplateContainerEnvValueSourceSecretKeyRefArgs(
                                    secret=hf_token_secret.secret_id,
                                    version="latest",
                                ),
                            ),
                        ),
                        # One image serves every registered language; the request's
                        # `language` picks the checkpoint. NER_MODEL is intentionally not
                        # set — the bare variable applies to every language and would force
                        # a non-English one onto the English model. Per-language defaults
                        # live in shared/languages/<lang>_config.py; override a single
                        # language with NER_MODEL_<LANG>.
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="TARGET_LANGUAGE", value=target_language
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="ENABLED_LANGUAGES", value="all"
                        ),
                        *_env_vars_when_set({"NER_MODEL_ES": ner_model_es}),
                    ],
                    liveness_probe=gcp.cloudrunv2.ServiceTemplateContainerLivenessProbeArgs(
                        http_get=gcp.cloudrunv2.ServiceTemplateContainerLivenessProbeHttpGetArgs(
                            path="/v1/health", port=5002
                        ),
                        initial_delay_seconds=30,
                        period_seconds=30,
                    ),
                    startup_probe=gcp.cloudrunv2.ServiceTemplateContainerStartupProbeArgs(
                        http_get=gcp.cloudrunv2.ServiceTemplateContainerStartupProbeHttpGetArgs(
                            path="/v1/health", port=5002
                        ),
                        initial_delay_seconds=60,
                        period_seconds=10,
                        failure_threshold=30,
                    ),
                )
            ],
        ),
    )

    # ── NEL service ───────────────────────────────────────────────────────────
    nel = gcp.cloudrunv2.Service(
        "nel-service",
        project=project,
        location=region,
        name="nel-service",
        ingress="INGRESS_TRAFFIC_ALL",
        template=gcp.cloudrunv2.ServiceTemplateArgs(
            service_account=nel_sa.email,
            scaling=gcp.cloudrunv2.ServiceTemplateScalingArgs(
                min_instance_count=0,
                max_instance_count=5,
            ),
            containers=[
                gcp.cloudrunv2.ServiceTemplateContainerArgs(
                    image=nel_image,
                    ports=[gcp.cloudrunv2.ServiceTemplateContainerPortArgs(container_port=5003)],
                    resources=gcp.cloudrunv2.ServiceTemplateContainerResourcesArgs(
                        limits={"cpu": "2", "memory": "4Gi"},
                        startup_cpu_boost=True,
                    ),
                    envs=[
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="HF_TOKEN",
                            value_source=gcp.cloudrunv2.ServiceTemplateContainerEnvValueSourceArgs(
                                secret_key_ref=gcp.cloudrunv2.ServiceTemplateContainerEnvValueSourceSecretKeyRefArgs(
                                    secret=hf_token_secret.secret_id,
                                    version="latest",
                                ),
                            ),
                        ),
                        # LINKER_MODEL and NEL_FILES_PATH are intentionally not set:
                        # both are global overrides that would pin every language to one
                        # model / one data directory. Each language's model and pack come
                        # from shared/languages/<lang>_config.py and
                        # nel/nel/files/<lang>/; override one with LINKER_MODEL_<LANG>.
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="TARGET_LANGUAGE", value=target_language
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="ENABLED_LANGUAGES", value="all"
                        ),
                    ],
                    liveness_probe=gcp.cloudrunv2.ServiceTemplateContainerLivenessProbeArgs(
                        http_get=gcp.cloudrunv2.ServiceTemplateContainerLivenessProbeHttpGetArgs(
                            path="/v1/health", port=5003
                        ),
                        initial_delay_seconds=30,
                        period_seconds=30,
                    ),
                    startup_probe=gcp.cloudrunv2.ServiceTemplateContainerStartupProbeArgs(
                        http_get=gcp.cloudrunv2.ServiceTemplateContainerStartupProbeHttpGetArgs(
                            path="/v1/health", port=5003
                        ),
                        initial_delay_seconds=30,
                        period_seconds=10,
                        # ~5.5 min total. Loading the baked-in models usually takes about a minute, but on
                        # a freshly pushed image the first imports of torch can take over 2 min.
                        failure_threshold=30,
                    ),
                )
            ],
        ),
    )

    # ── NEL v2 service ────────────────────────────────────────────────────────
    nel_v2 = gcp.cloudrunv2.Service(
        "nel-v2-service",
        project=project,
        location=region,
        name="nel-v2-service",
        ingress="INGRESS_TRAFFIC_ALL",
        template=gcp.cloudrunv2.ServiceTemplateArgs(
            service_account=nel_v2_sa.email,
            vpc_access=egress_vpc_access,
            scaling=gcp.cloudrunv2.ServiceTemplateScalingArgs(
                min_instance_count=0,
                max_instance_count=5,
            ),
            containers=[
                gcp.cloudrunv2.ServiceTemplateContainerArgs(
                    image=nel_v2_image,
                    ports=[gcp.cloudrunv2.ServiceTemplateContainerPortArgs(container_port=5003)],
                    resources=gcp.cloudrunv2.ServiceTemplateContainerResourcesArgs(
                        limits={"cpu": "2", "memory": "4Gi"},
                        startup_cpu_boost=True,
                    ),
                    envs=[
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="APPLICATION_MONGODB_URI",
                            value_source=gcp.cloudrunv2.ServiceTemplateContainerEnvValueSourceArgs(
                                secret_key_ref=gcp.cloudrunv2.ServiceTemplateContainerEnvValueSourceSecretKeyRefArgs(
                                    secret=mongodb_uri_secret.secret_id,
                                    version="latest",
                                ),
                            ),
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="TAXONOMY_MONGODB_URI",
                            value_source=gcp.cloudrunv2.ServiceTemplateContainerEnvValueSourceArgs(
                                secret_key_ref=gcp.cloudrunv2.ServiceTemplateContainerEnvValueSourceSecretKeyRefArgs(
                                    secret=taxonomy_mongodb_uri_secret.secret_id,
                                    version="latest",
                                ),
                            ),
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="APPLICATION_DATABASE_NAME", value=mongodb_db_name
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="TAXONOMY_DATABASE_NAME", value=taxonomy_mongodb_db_name
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="TAXONOMY_API_BASE_URL", value=taxonomy_api_base_url
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="DEFAULT_NEL_MODEL_ID", value=default_nel_model_id
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="DEFAULT_TAXONOMY_MODEL_ID", value=default_taxonomy_model_id
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="VERTEX_API_REGION", value=vertex_api_region
                        ),
                        # The (taxonomy model, embedding model) pair a request with
                        # language=es links with. Unset keeps the defaults in
                        # shared/languages/es_config.py.
                        *_env_vars_when_set(
                            {
                                "TAXONOMY_MODEL_ID_ES": taxonomy_model_id_es,
                                "NEL_V2_MODEL_ID_ES": nel_v2_model_id_es,
                            }
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="TARGET_ENVIRONMENT_TYPE", value=env
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="CORS_ALLOWED_ORIGINS", value=app_origin
                        ),
                    ],
                    startup_probe=gcp.cloudrunv2.ServiceTemplateContainerStartupProbeArgs(
                        http_get=gcp.cloudrunv2.ServiceTemplateContainerStartupProbeHttpGetArgs(
                            path="/v2/nel/health", port=5003
                        ),
                        initial_delay_seconds=30,
                        period_seconds=10,
                        failure_threshold=18,  # 3 min total: model loads on first request
                    ),
                    liveness_probe=gcp.cloudrunv2.ServiceTemplateContainerLivenessProbeArgs(
                        http_get=gcp.cloudrunv2.ServiceTemplateContainerLivenessProbeHttpGetArgs(
                            path="/v2/nel/health", port=5003
                        ),
                        initial_delay_seconds=30,
                        period_seconds=30,
                    ),
                )
            ],
        ),
        opts=egress_opts,
    )

    # ── Classify v2 service ───────────────────────────────────────────────────
    classify_v2 = gcp.cloudrunv2.Service(
        "classify-v2-service",
        project=project,
        location=region,
        name="classify-v2-service",
        ingress="INGRESS_TRAFFIC_ALL",
        template=gcp.cloudrunv2.ServiceTemplateArgs(
            service_account=classify_v2_sa.email,
            vpc_access=egress_vpc_access,
            scaling=gcp.cloudrunv2.ServiceTemplateScalingArgs(
                min_instance_count=1,
                max_instance_count=10,
            ),
            containers=[
                gcp.cloudrunv2.ServiceTemplateContainerArgs(
                    image=classify_v2_image,
                    ports=[gcp.cloudrunv2.ServiceTemplateContainerPortArgs(container_port=5004)],
                    resources=gcp.cloudrunv2.ServiceTemplateContainerResourcesArgs(
                        limits={"cpu": "2", "memory": "2Gi"},
                        startup_cpu_boost=True,
                    ),
                    envs=[
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="NER_API_URL", value=ner.uri
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="NEL_V2_API_URL", value=nel_v2.uri
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="TARGET_ENVIRONMENT_TYPE", value=env
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="CORS_ALLOWED_ORIGINS", value=app_origin
                        ),
                    ],
                    startup_probe=gcp.cloudrunv2.ServiceTemplateContainerStartupProbeArgs(
                        http_get=gcp.cloudrunv2.ServiceTemplateContainerStartupProbeHttpGetArgs(
                            path="/v2/classify/health", port=5004
                        ),
                        initial_delay_seconds=10,
                        period_seconds=10,
                        failure_threshold=12,
                    ),
                    liveness_probe=gcp.cloudrunv2.ServiceTemplateContainerLivenessProbeArgs(
                        http_get=gcp.cloudrunv2.ServiceTemplateContainerLivenessProbeHttpGetArgs(
                            path="/v2/classify/health", port=5004
                        ),
                        initial_delay_seconds=10,
                        period_seconds=30,
                    ),
                )
            ],
        ),
        opts=egress_opts,
    )

    # Allow Classify v2 SA to invoke NER (v1) and NEL v2 internally
    gcp.cloudrunv2.ServiceIamMember(
        "ner-classify-v2-invoker",
        project=project,
        location=region,
        name=ner.name,
        role="roles/run.invoker",
        member=classify_v2_sa.email.apply(lambda e: f"serviceAccount:{e}"),
    )

    gcp.cloudrunv2.ServiceIamMember(
        "nel-v2-classify-v2-invoker",
        project=project,
        location=region,
        name=nel_v2.name,
        role="roles/run.invoker",
        member=classify_v2_sa.email.apply(lambda e: f"serviceAccount:{e}"),
    )

    # Allow NEL v2 SA to call Vertex AI for embeddings
    gcp.projects.IAMMember(
        "nel-v2-vertex-ai-user",
        project=project,
        role="roles/aiplatform.user",
        member=nel_v2_sa.email.apply(lambda e: f"serviceAccount:{e}"),
    )

    # ── Classify service ──────────────────────────────────────────────────────
    # Declared last so it can reference every peer's URL for unified /docs.
    classify = gcp.cloudrunv2.Service(
        "classify-service",
        project=project,
        location=region,
        name="classify-service",
        ingress="INGRESS_TRAFFIC_ALL",  # API Gateway ESPv2 calls Cloud Run directly (not via LB), so all traffic must be allowed; IAM protects access
        template=gcp.cloudrunv2.ServiceTemplateArgs(
            service_account=classify_sa.email,
            vpc_access=egress_vpc_access,
            scaling=gcp.cloudrunv2.ServiceTemplateScalingArgs(
                min_instance_count=1,
                max_instance_count=10,
            ),
            containers=[
                gcp.cloudrunv2.ServiceTemplateContainerArgs(
                    image=classify_image,
                    ports=[gcp.cloudrunv2.ServiceTemplateContainerPortArgs(container_port=5001)],
                    resources=gcp.cloudrunv2.ServiceTemplateContainerResourcesArgs(
                        limits={"cpu": "2", "memory": "2Gi"},
                        startup_cpu_boost=True,
                    ),
                    envs=[
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="NER_API_URL", value=ner.uri
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="NEL_API_URL", value=nel.uri
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="NEL_V2_API_URL", value=nel_v2.uri
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="CLASSIFY_V2_API_URL", value=classify_v2.uri
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="GATEWAY_BASE_URL", value=gateway_base_url
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="APPLICATION_MONGODB_URI",
                            value_source=gcp.cloudrunv2.ServiceTemplateContainerEnvValueSourceArgs(
                                secret_key_ref=gcp.cloudrunv2.ServiceTemplateContainerEnvValueSourceSecretKeyRefArgs(
                                    secret=mongodb_uri_secret.secret_id,
                                    version="latest",
                                ),
                            ),
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="MONGODB_DB_NAME", value=mongodb_db_name
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="MAX_TEXT_LENGTH", value="50000"
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="MAX_BATCH_SIZE", value="500"
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="FIREBASE_PROJECT_ID", value=firebase_project_id
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="GCP_PROJECT_ID", value=project
                        ),
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="GCP_API_MANAGED_SERVICE", value=managed_service
                        ),
                        # Language for API keys with none of their own; forwarded to NER and NEL.
                        gcp.cloudrunv2.ServiceTemplateContainerEnvArgs(
                            name="TARGET_LANGUAGE", value=target_language
                        ),
                    ],
                    startup_probe=gcp.cloudrunv2.ServiceTemplateContainerStartupProbeArgs(
                        http_get=gcp.cloudrunv2.ServiceTemplateContainerStartupProbeHttpGetArgs(
                            path="/v1/health", port=5001
                        ),
                        initial_delay_seconds=10,
                        period_seconds=10,
                        failure_threshold=12,  # 2 min total
                    ),
                    liveness_probe=gcp.cloudrunv2.ServiceTemplateContainerLivenessProbeArgs(
                        http_get=gcp.cloudrunv2.ServiceTemplateContainerLivenessProbeHttpGetArgs(
                            path="/v1/health", port=5001
                        ),
                        initial_delay_seconds=10,
                        period_seconds=30,
                    ),
                )
            ],
        ),
        opts=egress_opts,
    )

    # Classify SA needs invoker on every peer so it can fetch /openapi.json
    # at startup (for unified /docs) and call NER+NEL for the classify pipeline.
    for peer_name, peer_service in (
        ("ner", ner),
        ("nel", nel),
        ("nel-v2", nel_v2),
        ("classify-v2", classify_v2),
    ):
        gcp.cloudrunv2.ServiceIamMember(
            f"{peer_name}-classify-invoker",
            project=project,
            location=region,
            name=peer_service.name,
            role="roles/run.invoker",
            member=classify_sa.email.apply(lambda e: f"serviceAccount:{e}"),
        )

    return ner, nel, classify, nel_v2, classify_v2

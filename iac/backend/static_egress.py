"""Static outbound IP for the classifier Cloud Run services (allow-listed on MongoDB Atlas).

A Cloud NAT gateway with one reserved external IP. nel-v2-service, classify-service and
classify-v2-service attach to the subnet created here with Direct VPC egress set to
ALL_TRAFFIC, so their outbound traffic always leaves from that address.
Allow-list it on MongoDB Atlas.

Every stack gets its own network and IP, named after the stack, in case stacks share a
GCP project. Same pattern as the matching engine (matching-engine/iac/backend).
ref: https://cloud.google.com/run/docs/configuring/static-outbound-ip
"""

from dataclasses import dataclass

import pulumi
import pulumi_gcp as gcp


@dataclass
class StaticEgress:
    vpc_access: gcp.cloudrunv2.ServiceTemplateVpcAccessArgs
    # Resources a service must wait for before its traffic can leave through the NAT.
    dependencies: list[pulumi.Resource]


def create_static_egress(*, project: str, region: str, env: str, subnet_cidr: str) -> StaticEgress:
    network = gcp.compute.Network(
        f"{env}-classifier-egress-network",
        name=f"{env}-classifier-egress-network",
        project=project,
        auto_create_subnetworks=False,
    )

    subnetwork = gcp.compute.Subnetwork(
        f"{env}-classifier-egress-subnet",
        name=f"{env}-classifier-egress-subnet",
        project=project,
        region=region,
        network=network.id,
        # Cloud Run takes an IP from this range for each running instance, across all
        # services attached here. Cloud Run recommends at least a /26.
        # ref: https://cloud.google.com/run/docs/configuring/vpc-direct-vpc#scale_up_and_scale_down
        ip_cidr_range=subnet_cidr,
        # Lets the services reach Google APIs (Secret Manager, Vertex) on internal routes.
        private_ip_google_access=True,
    )

    address = gcp.compute.Address(
        f"{env}-classifier-egress-static-ip",
        name=f"{env}-classifier-egress-static-ip",
        project=project,
        region=region,
        description=f"Outbound IP of the classifier services ({env}); allow-listed on MongoDB Atlas.",
        # Losing this address would silently break the Atlas allow-list.
        opts=pulumi.ResourceOptions(protect=True),
    )

    router = gcp.compute.Router(
        f"{env}-classifier-egress-router",
        name=f"{env}-classifier-egress-router",
        project=project,
        region=region,
        network=network.id,
    )

    router_nat = gcp.compute.RouterNat(
        f"{env}-classifier-egress-nat",
        name=f"{env}-classifier-egress-nat",
        project=project,
        region=region,
        router=router.name,
        nat_ip_allocate_option="MANUAL_ONLY",
        nat_ips=[address.self_link],
        source_subnetwork_ip_ranges_to_nat="ALL_SUBNETWORKS_ALL_IP_RANGES",
        opts=pulumi.ResourceOptions(depends_on=[subnetwork]),
    )

    # The IP to allow-list on MongoDB Atlas for this stack.
    pulumi.export("egressStaticIp", address.address)

    return StaticEgress(
        vpc_access=gcp.cloudrunv2.ServiceTemplateVpcAccessArgs(
            network_interfaces=[
                gcp.cloudrunv2.ServiceTemplateVpcAccessNetworkInterfaceArgs(
                    network=network.id,
                    subnetwork=subnetwork.id,
                )
            ],
            egress="ALL_TRAFFIC",
        ),
        dependencies=[router_nat],
    )

"""
Submit PersonalVoice AI training job to Azure ML.

Usage:
    # First time setup (creates workspace, compute, etc.)
    python scripts/azure_submit.py --setup

    # Submit training job
    python scripts/azure_submit.py --submit

    # Check job status
    python scripts/azure_submit.py --status <job-name>

    # Download trained adapter
    python scripts/azure_submit.py --download <job-name>

Prerequisites:
    pip install azure-ai-ml azure-identity
    az login  (Azure CLI authentication)
"""

import argparse
import os
import sys
from pathlib import Path

from azure.ai.ml import MLClient, Input, command
from azure.ai.ml.entities import (
    AmlCompute,
    Environment,
)
from azure.identity import DefaultAzureCredential


# ── Configuration ───────────────────────────────────────────────
# Update these to match your Azure setup
SUBSCRIPTION_ID = None  # Set via --subscription or will prompt
RESOURCE_GROUP = "personalvoice-rg"
WORKSPACE_NAME = "personalvoice-ws"
LOCATION = "eastus"  # Pick a region with GPU availability
COMPUTE_NAME = "gpu-t4"
COMPUTE_SIZE = "Standard_NC4as_T4_v3"  # T4 16GB GPU, ~$0.50/hr
COMPUTE_MIN_INSTANCES = 0  # Scale to 0 when idle (no cost!)
COMPUTE_MAX_INSTANCES = 1
# ────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).parent.parent


def get_client(subscription_id: str) -> MLClient:
    """Get authenticated Azure ML client."""
    credential = DefaultAzureCredential()
    return MLClient(
        credential=credential,
        subscription_id=subscription_id,
        resource_group_name=RESOURCE_GROUP,
        workspace_name=WORKSPACE_NAME,
    )


def setup_workspace(subscription_id: str):
    """Create Azure ML workspace and GPU compute cluster."""
    from azure.ai.ml.entities import Workspace

    credential = DefaultAzureCredential()

    # Step 1: Create workspace (if it doesn't exist)
    print(f"\n{'='*60}")
    print("AZURE ML SETUP")
    print(f"{'='*60}")

    # First try to get existing workspace
    try:
        ml_client = MLClient(
            credential=credential,
            subscription_id=subscription_id,
            resource_group_name=RESOURCE_GROUP,
            workspace_name=WORKSPACE_NAME,
        )
        ws = ml_client.workspaces.get(WORKSPACE_NAME)
        print(f"\n✓ Workspace '{WORKSPACE_NAME}' already exists in {ws.location}")
    except Exception:
        print(f"\nCreating resource group '{RESOURCE_GROUP}' in {LOCATION}...")
        from azure.mgmt.resource import ResourceManagementClient
        resource_client = ResourceManagementClient(credential, subscription_id)
        resource_client.resource_groups.create_or_update(
            RESOURCE_GROUP,
            {"location": LOCATION},
        )
        print(f"✓ Resource group created!")

        print(f"\nCreating workspace '{WORKSPACE_NAME}' in {LOCATION}...")
        print("(This takes 2-3 minutes on first run)")

        # Create workspace via client with resource group
        ml_client = MLClient(
            credential=credential,
            subscription_id=subscription_id,
            resource_group_name=RESOURCE_GROUP,
        )
        ws = Workspace(
            name=WORKSPACE_NAME,
            resource_group=RESOURCE_GROUP,
            location=LOCATION,
        )
        ml_client.workspaces.begin_create(ws).result()
        print(f"✓ Workspace created!")

        # Reconnect with workspace context
        ml_client = MLClient(
            credential=credential,
            subscription_id=subscription_id,
            resource_group_name=RESOURCE_GROUP,
            workspace_name=WORKSPACE_NAME,
        )

    # Step 2: Create GPU compute cluster
    print(f"\nSetting up compute cluster '{COMPUTE_NAME}'...")
    try:
        compute = ml_client.compute.get(COMPUTE_NAME)
        print(f"✓ Compute '{COMPUTE_NAME}' already exists ({compute.size})")
    except Exception:
        print(f"Creating compute cluster: {COMPUTE_SIZE}")
        print(f"  Min instances: {COMPUTE_MIN_INSTANCES} (scales to 0 = no idle cost)")
        print(f"  Max instances: {COMPUTE_MAX_INSTANCES}")
        print(f"  Using low-priority (spot) pricing for ~70% savings")

        compute = AmlCompute(
            name=COMPUTE_NAME,
            size=COMPUTE_SIZE,
            min_instances=COMPUTE_MIN_INSTANCES,
            max_instances=COMPUTE_MAX_INSTANCES,
            tier="dedicated",  # Using dedicated since student sub has 0 low-priority quota
            idle_time_before_scale_down=300,  # 5 min idle → scale to 0
        )
        ml_client.compute.begin_create_or_update(compute).result()
        print(f"✓ Compute cluster created!")

    print(f"\n{'='*60}")
    print("SETUP COMPLETE")
    print(f"{'='*60}")
    print(f"\nWorkspace:  {WORKSPACE_NAME}")
    print(f"Resource:   {RESOURCE_GROUP}")
    print(f"Compute:    {COMPUTE_NAME} ({COMPUTE_SIZE})")
    print(f"Region:     {LOCATION}")
    print(f"\nEstimated training cost: $1-3 (spot pricing)")
    print(f"Your budget: $100 → ~30-100 training runs!")
    print(f"\nNext step: python scripts/azure_submit.py --submit")


def submit_job(
    subscription_id: str,
    base_model: str = "meta-llama/Llama-3.1-8B-Instruct",
    num_epochs: int = 3,
    lora_rank: int = 64,
    learning_rate: float = 2e-4,
    max_seq_length: int = 2048,
    batch_size: int = 2,
    gradient_accumulation: int = 8,
):
    """Submit training job to Azure ML."""
    ml_client = get_client(subscription_id)

    print(f"\n{'='*60}")
    print("SUBMITTING TRAINING JOB")
    print(f"{'='*60}")

    # Create environment
    print("\nCreating training environment...")
    env = Environment(
        name="personalvoice-training",
        description="PersonalVoice QLoRA fine-tuning environment",
        conda_file=str(PROJECT_ROOT / "configs" / "azure_env.yml"),
        image="mcr.microsoft.com/azureml/curated/acft-hf-nlp-gpu:latest",
    )

    # Upload training data
    data_dir = PROJECT_ROOT / "data" / "datasets"
    if not (data_dir / "train.jsonl").exists():
        print(f"ERROR: Training data not found at {data_dir}/train.jsonl")
        print("Run the preprocessing pipeline first!")
        sys.exit(1)

    train_count = sum(1 for _ in open(data_dir / "train.jsonl"))
    test_count = sum(1 for _ in open(data_dir / "test.jsonl"))
    print(f"Training data: {train_count} train, {test_count} test examples")

    # Define the command job
    print(f"\nJob configuration:")
    print(f"  Model:       {base_model}")
    print(f"  LoRA rank:   {lora_rank}")
    print(f"  Epochs:      {num_epochs}")
    print(f"  LR:          {learning_rate}")
    print(f"  Seq length:  {max_seq_length}")
    print(f"  Batch size:  {batch_size} (effective: {batch_size * gradient_accumulation})")
    print(f"  Compute:     {COMPUTE_NAME} ({COMPUTE_SIZE})")

    job = command(
        code=str(PROJECT_ROOT),
        command=(
            "python scripts/azure_train.py "
            "--data-dir ${{inputs.training_data}} "
            "--output-dir ${{outputs.model}} "
            f"--base-model {base_model} "
            f"--lora-rank {lora_rank} "
            f"--lora-alpha {lora_rank * 2} "
            f"--num-epochs {num_epochs} "
            f"--batch-size {batch_size} "
            f"--gradient-accumulation {gradient_accumulation} "
            f"--learning-rate {learning_rate} "
            f"--max-seq-length {max_seq_length}"
        ),
        inputs={
            "training_data": Input(
                type="uri_folder",
                path=str(data_dir),
            ),
        },
        outputs={
            "model": {},  # Azure ML will create an output location
        },
        environment=env,
        environment_variables={
            "HF_TOKEN": os.environ.get("HF_TOKEN", ""),
            "HUGGING_FACE_HUB_TOKEN": os.environ.get("HF_TOKEN", ""),
        },
        compute=COMPUTE_NAME,
        display_name=f"personalvoice-r{lora_rank}-e{num_epochs}-lr{learning_rate}",
        description=f"PersonalVoice QLoRA training: {base_model}, rank={lora_rank}, epochs={num_epochs}",
        instance_count=1,
        distribution=None,
    )

    # Submit
    print("\nSubmitting job...")
    returned_job = ml_client.jobs.create_or_update(job)

    print(f"\n{'='*60}")
    print("JOB SUBMITTED SUCCESSFULLY")
    print(f"{'='*60}")
    print(f"\nJob name:   {returned_job.name}")
    print(f"Status:     {returned_job.status}")
    print(f"Studio URL: {returned_job.studio_url}")
    print(f"\nMonitor your job:")
    print(f"  python scripts/azure_submit.py --status {returned_job.name}")
    print(f"\nOr open the Studio URL above to watch logs in real-time.")
    print(f"\nOnce complete, download the adapter:")
    print(f"  python scripts/azure_submit.py --download {returned_job.name}")

    return returned_job.name


def check_status(subscription_id: str, job_name: str):
    """Check status of a training job."""
    ml_client = get_client(subscription_id)
    job = ml_client.jobs.get(job_name)

    print(f"\nJob: {job.display_name}")
    print(f"Status: {job.status}")

    if job.status == "Completed":
        print(f"\n✓ Training complete!")
        print(f"Download the adapter:")
        print(f"  python scripts/azure_submit.py --download {job_name}")
    elif job.status == "Failed":
        print(f"\n✗ Job failed. Check logs at:")
        print(f"  {job.studio_url}")
    elif job.status in ("Running", "Preparing", "Queued"):
        print(f"\nJob is {job.status.lower()}...")
        print(f"Watch live: {job.studio_url}")
    else:
        print(f"\nStudio URL: {job.studio_url}")


def download_model(subscription_id: str, job_name: str, output_path: str = None):
    """Download trained LoRA adapter from completed job."""
    ml_client = get_client(subscription_id)
    job = ml_client.jobs.get(job_name)

    if job.status != "Completed":
        print(f"Job status is '{job.status}' — must be 'Completed' to download.")
        return

    if output_path is None:
        output_path = str(PROJECT_ROOT / "models" / "adapters" / "azure")

    print(f"\nDownloading adapter from job '{job_name}'...")
    print(f"Saving to: {output_path}")

    ml_client.jobs.download(
        name=job_name,
        download_path=output_path,
        output_name="model",
    )

    print(f"\n✓ Adapter downloaded to {output_path}")
    print(f"\nTo use the model, update your config.yaml:")
    print(f"  inference:")
    print(f"    adapter_path: \"{output_path}/named-outputs/model/final_adapter\"")


def main():
    parser = argparse.ArgumentParser(description="Azure ML Training for PersonalVoice AI")
    parser.add_argument("--subscription", type=str, help="Azure subscription ID")
    parser.add_argument("--setup", action="store_true", help="Create workspace & compute")
    parser.add_argument("--submit", action="store_true", help="Submit training job")
    parser.add_argument("--status", type=str, help="Check job status", metavar="JOB_NAME")
    parser.add_argument("--download", type=str, help="Download trained model", metavar="JOB_NAME")
    parser.add_argument("--output-path", type=str, help="Local path for downloaded model")

    # Training hyperparameters (for --submit)
    parser.add_argument("--base-model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--num-epochs", type=int, default=3)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=8)

    args = parser.parse_args()

    # Get subscription ID
    sub_id = args.subscription or SUBSCRIPTION_ID
    if not sub_id:
        print("Azure Subscription ID required.")
        print("Find it at: https://portal.azure.com → Subscriptions")
        sub_id = input("Enter your subscription ID: ").strip()
        if not sub_id:
            print("No subscription ID provided. Exiting.")
            sys.exit(1)

    if args.setup:
        setup_workspace(sub_id)
    elif args.submit:
        submit_job(
            sub_id,
            base_model=args.base_model,
            num_epochs=args.num_epochs,
            lora_rank=args.lora_rank,
            learning_rate=args.learning_rate,
            max_seq_length=args.max_seq_length,
            batch_size=args.batch_size,
            gradient_accumulation=args.gradient_accumulation,
        )
    elif args.status:
        check_status(sub_id, args.status)
    elif args.download:
        download_model(sub_id, args.download, args.output_path)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

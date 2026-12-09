from pathlib import Path

import boto3
from botocore.config import Config

from app.core.config import settings


def is_object_storage_configured() -> bool:
    return bool(
        settings.aws_endpoint_url_s3
        and settings.aws_access_key_id
        and settings.aws_secret_access_key
    )


def get_s3_client():
    """Return a boto3 S3 client configured for Neon Object Storage (path-style + SigV4)."""
    if not is_object_storage_configured():
        return None
    return boto3.client(
        "s3",
        endpoint_url=settings.aws_endpoint_url_s3,
        region_name=settings.aws_region,
        aws_access_key_id=settings.aws_access_key_id,
        aws_secret_access_key=settings.aws_secret_access_key,
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
        ),
    )


def upload_file_to_bucket(local_path: Path, object_key: str) -> bool:
    """Upload a local file to the Neon Object Storage bucket."""
    client = get_s3_client()
    if client is None:
        return False
    client.upload_file(str(local_path), settings.neon_bucket_name, object_key)
    return True


def download_file_from_bucket(object_key: str, dest_path: Path) -> bool:
    """Download an object from Neon Object Storage to dest_path."""
    client = get_s3_client()
    if client is None:
        return False
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    client.download_file(settings.neon_bucket_name, object_key, str(dest_path))
    return True


def delete_object_from_bucket(object_key: str) -> bool:
    """Delete an object from Neon Object Storage."""
    client = get_s3_client()
    if client is None:
        return False
    client.delete_object(Bucket=settings.neon_bucket_name, Key=object_key)
    return True


def check_bucket_health() -> str:
    """Verify Neon Object Storage bucket is reachable."""
    client = get_s3_client()
    if client is None:
        return "disabled"
    try:
        client.head_bucket(Bucket=settings.neon_bucket_name)
        return "ok"
    except Exception:
        return "error"

"""
Quick S3 connection check.

Loads AWS credentials from .env and verifies:
  1. Credentials exist and are valid
  2. The bucket you specified is reachable
  3. Lists objects in the rag-artifacts/ prefix so you can see what's there

USAGE:
  Edit BUCKET_NAME below to match your bucket, then:
    python check_s3.py
"""

import os
import sys

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("ERROR: python-dotenv not installed. Run: pip install python-dotenv")
    sys.exit(1)

try:
    import boto3
    from botocore.exceptions import ClientError, NoCredentialsError
except ImportError:
    print("ERROR: boto3 not installed. Run: pip install boto3")
    sys.exit(1)


# ─────────────────────────────────────────────
# EDIT THIS to match the bucket you created
# ─────────────────────────────────────────────
BUCKET_NAME = "bdfp-rag-2026"
PREFIX      = ""    # empty = list everything in bucket root


def main():
    print(f"\n{'='*60}")
    print(f"  S3 Connection Check")
    print(f"{'='*60}")
    
    # 1. Verify env vars are loaded
    if not os.environ.get("AWS_ACCESS_KEY_ID"):
        print("\nERROR: AWS_ACCESS_KEY_ID not found in environment.")
        print("  Check that .env contains:")
        print("    AWS_ACCESS_KEY_ID=AKIA...")
        print("    AWS_SECRET_ACCESS_KEY=...")
        print("    AWS_DEFAULT_REGION=us-east-1")
        sys.exit(1)
    
    region = os.environ.get("AWS_DEFAULT_REGION", "(not set)")
    key_id = os.environ.get("AWS_ACCESS_KEY_ID", "")
    print(f"\n  Region: {region}")
    print(f"  Access key starts with: {key_id[:8]}... (last 4: ...{key_id[-4:]})")
    
    # 2. Try to connect to S3
    try:
        s3 = boto3.client("s3")
        # Calling list_buckets confirms credentials are valid
        s3.list_buckets()
        print(f"  ✓ Credentials valid")
    except NoCredentialsError:
        print(f"\nERROR: AWS credentials not picked up by boto3.")
        sys.exit(1)
    except ClientError as e:
        print(f"\nERROR: AWS rejected credentials: {e}")
        sys.exit(1)
    
    # 3. Try to list the bucket contents
    location = f"s3://{BUCKET_NAME}/{PREFIX}" if PREFIX else f"s3://{BUCKET_NAME}/"
    print(f"\n  Listing {location} ...")
    try:
        response = s3.list_objects_v2(Bucket=BUCKET_NAME, Prefix=PREFIX)
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "Unknown")
        if code == "NoSuchBucket":
            print(f"\nERROR: Bucket '{BUCKET_NAME}' does not exist.")
            print(f"  Edit BUCKET_NAME in this script to match your actual bucket.")
        elif code == "AccessDenied":
            print(f"\nERROR: Access denied. Your IAM user lacks S3 permissions.")
            print(f"  Make sure the user has the AmazonS3FullAccess policy attached.")
        else:
            print(f"\nERROR: {e}")
        sys.exit(1)
    
    objects = response.get("Contents", [])
    if not objects:
        print(f"  ⚠ Bucket exists but no objects found.")
        print(f"  Did you upload the files to the bucket?")
        sys.exit(1)
    
    print(f"  ✓ Found {len(objects)} object(s):\n")
    for obj in objects:
        size_mb = obj["Size"] / (1024 * 1024)
        print(f"    {obj['Key']:50s}  {size_mb:>8.1f} MB")
    
    print(f"\n  ✓ Everything works. You're ready to wire S3 into your RAG scripts.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()

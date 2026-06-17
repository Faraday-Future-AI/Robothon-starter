#!/usr/bin/env python3
"""
FFAI Robothon Summer 2026 - Automated Submission Script v2
Uses command-line arguments instead of interactive input.
"""

import os
import subprocess
import json
import argparse
import sys

def run_command(cmd, cwd=None, verbose=True):
    """Run a command and return success status."""
    if verbose:
        print(f"\n{'='*60}")
        print(f"Executing: {cmd}")
        print('='*60)
    
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            shell=True,
            capture_output=True,
            text=True,
            check=True
        )
        if verbose:
            print(f"Output:\n{result.stdout}")
        return True, result.stdout
    except subprocess.CalledProcessError as e:
        print(f"Error:\n{e.stderr}")
        return False, e.stderr

def load_registration():
    """Load registration information."""
    with open('registration.json', 'r', encoding='utf-8') as f:
        return json.load(f)

def setup_git(github_username, github_email):
    """Configure git user."""
    print("\n⚙️ Configuring Git...")
    run_command(f'git config user.name "{github_username}"')
    run_command(f'git config user.email "{github_email}"')
    run_command(f'git config credential.helper store')
    print("✅ Git configured successfully")

def create_commit(uuid, project_title):
    """Create git commit."""
    print("\n📝 Creating commit...")
    run_command('git add .')
    commit_msg = f"Submission: {project_title} - UUID: {uuid}"
    run_command(f'git commit -m "{commit_msg}"')
    print("✅ Commit created")

def add_remote(github_username):
    """Add remote repository."""
    print("\n🔗 Adding remote repository...")
    remote_url = f"https://github.com/{github_username}/Robothon-starter.git"
    run_command(f'git remote add origin {remote_url}')
    print(f"✅ Remote added: {remote_url}")
    return remote_url

def push_to_github(github_username, github_token=None):
    """Push to GitHub using token authentication."""
    print("\n📤 Pushing to GitHub...")
    
    if github_token:
        # Use token for authentication
        url = f"https://{github_username}:{github_token}@github.com/{github_username}/Robothon-starter.git"
        run_command(f'git remote set-url origin {url}')
        success, output = run_command('git push -u origin main')
    else:
        # Try standard push (will prompt for credentials)
        success, output = run_command('git push -u origin main')
    
    if success:
        print("✅ Push successful!")
        return True
    else:
        print("❌ Push failed")
        print("Hint: If you have 2FA enabled, use --token parameter with a Personal Access Token")
        return False

def main():
    parser = argparse.ArgumentParser(description='FFAI Robothon Auto Submission')
    parser.add_argument('--username', required=True, help='GitHub username')
    parser.add_argument('--email', required=True, help='GitHub email')
    parser.add_argument('--token', help='GitHub Personal Access Token (for 2FA)')
    args = parser.parse_args()

    print("=" * 70)
    print("🤖 FFAI Robothon Summer 2026 - Automated Submission v2")
    print("=" * 70)
    
    # Load registration
    registration = load_registration()
    uuid = registration['uuid']
    project_title = registration['project_title']
    
    print(f"\n📋 Project Info:")
    print(f"   UUID: {uuid}")
    print(f"   Title: {project_title}")
    print(f"   GitHub User: {args.username}")
    
    # Step 1: Check git
    print("\n🔍 Step 1: Checking git installation...")
    success, _ = run_command('git --version', verbose=False)
    if not success:
        print("❌ Git is not installed")
        sys.exit(1)
    print("✅ Git is installed")
    
    # Step 2: Initialize git repo
    print("\n📦 Step 2: Initializing repository...")
    if not os.path.exists('.git'):
        run_command('git init')
    print("✅ Repository ready")
    
    # Step 3: Configure git
    setup_git(args.username, args.email)
    
    # Step 4: Create commit
    create_commit(uuid, project_title)
    
    # Step 5: Add remote
    add_remote(args.username)
    
    # Step 6: Push
    success = push_to_github(args.username, args.token)
    
    if success:
        print("\n🎉 Submission process completed!")
        print("\n📬 Next steps:")
        print(f"   1. Visit: https://github.com/{args.username}/Robothon-starter/compare")
        print("   2. Click 'Compare & pull request'")
        print(f"   3. Title: {project_title}")
        print(f"   4. Description must include: UUID: {uuid}")
        print("   5. Click 'Create pull request'")
        print("   6. On competition website, click '我已提交 PR'")
    else:
        print("\n❌ Push failed. Please try again with --token parameter.")

if __name__ == '__main__':
    main()
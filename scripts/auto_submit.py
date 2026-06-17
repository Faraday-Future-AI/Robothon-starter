#!/usr/bin/env python3
"""
FFAI Robothon Summer 2026 - Interactive Auto Submission Script
Automates most steps and pauses for user input when needed.
"""

import os
import subprocess
import json
import getpass

def run_command(cmd, cwd=None, interactive=False):
    """Run a command."""
    print(f"\n{'='*60}")
    print(f"Executing: {cmd}")
    print('='*60)
    
    if interactive:
        # For commands that need user input (like git push)
        result = subprocess.run(cmd, cwd=cwd, shell=True)
        return result.returncode == 0
    else:
        try:
            result = subprocess.run(
                cmd,
                cwd=cwd,
                shell=True,
                capture_output=True,
                text=True,
                check=True
            )
            print(f"Output:\n{result.stdout}")
            return True
        except subprocess.CalledProcessError as e:
            print(f"Error:\n{e.stderr}")
            return False

def load_registration():
    """Load registration information."""
    with open('registration.json', 'r', encoding='utf-8') as f:
        return json.load(f)

def main():
    print("=" * 70)
    print("🤖 FFAI Robothon Summer 2026 - Interactive Submission")
    print("=" * 70)
    
    # Load registration
    registration = load_registration()
    uuid = registration['uuid']
    project_title = registration['project_title']
    
    print(f"\n📋 Project Info:")
    print(f"   UUID: {uuid}")
    print(f"   Title: {project_title}")
    
    # Step 1: Get GitHub credentials
    print("\n🔐 Step 1: Enter your GitHub credentials")
    github_username = input("   GitHub Username: ").strip()
    github_email = input("   GitHub Email: ").strip()
    # Note: Password is not stored, will be entered when needed
    
    # Step 2: Check git installation
    print("\n🔍 Step 2: Checking git installation...")
    if not run_command('git --version'):
        print("❌ Git is not installed. Please install Git first.")
        return
    
    # Step 3: Configure git
    print("\n⚙️ Step 3: Configuring Git...")
    run_command(f'git config user.name "{github_username}"')
    run_command(f'git config user.email "{github_email}"')
    
    # Step 4: Initialize git repo if not already
    print("\n📦 Step 4: Preparing repository...")
    if not os.path.exists('.git'):
        run_command('git init')
    
    # Step 5: Add all files
    print("\n📥 Step 5: Adding files...")
    run_command('git add .')
    
    # Step 6: Commit
    print("\n📝 Step 6: Creating commit...")
    commit_msg = f"Submission: {project_title} - UUID: {uuid}"
    run_command(f'git commit -m "{commit_msg}"')
    
    # Step 7: Add remote (user needs to fork first)
    print("\n🔗 Step 7: Adding remote repository")
    print("   Please first fork the official repository:")
    print("   https://github.com/Faraday-Future-AI/Robothon-starter")
    input("   Press Enter after forking...")
    
    remote_url = f"https://github.com/{github_username}/Robothon-starter.git"
    run_command(f'git remote add origin {remote_url}')
    
    # Step 8: Push (interactive - will ask for password/token)
    print("\n📤 Step 8: Pushing to GitHub")
    print("   You will be asked to enter your GitHub credentials below:")
    print("   Note: For GitHub accounts with 2FA, use a Personal Access Token as password")
    print("   Creating Personal Access Token: https://github.com/settings/tokens")
    print("   Required scopes: repo")
    
    success = run_command('git push -u origin main', interactive=True)
    
    if success:
        print("\n✅ Push successful!")
        print("\n🎉 Now create a Pull Request:")
        print(f"   Visit: https://github.com/{github_username}/Robothon-starter/compare")
        print("   Click 'Compare & pull request'")
        print(f"   Title: {project_title}")
        print(f"   Description must include: UUID: {uuid}")
        print("\n📬 Don't forget to click '我已提交 PR' on the competition website!")
    else:
        print("\n❌ Push failed. Please try again.")
        print("   Common issues:")
        print("   - Incorrect username/password")
        print("   - Need to use Personal Access Token (if 2FA is enabled)")
        print("   - Repository not properly forked")

if __name__ == '__main__':
    main()
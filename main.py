#!/usr/bin/env python3
"""
Main entry point for the PbRL FetchPush system.

This script provides easy access to all the main functionality:
- Training the PbRL system
- Running demonstrations
- Checking training status
- Running tests
"""

import sys
import os
import argparse

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def main():
    parser = argparse.ArgumentParser(description='PbRL FetchPush System')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Training command
    train_parser = subparsers.add_parser('train', help='Train the PbRL system')
    train_parser.add_argument('--resume', action='store_true', help='Resume training from checkpoint')
    train_parser.add_argument('--iterations', type=int, default=100, help='Number of training iterations')
    train_parser.add_argument('--quick', action='store_true', help='Quick training for testing')
    
    # Demo commands
    subparsers.add_parser('demo', help='Run visual demonstration')
    subparsers.add_parser('before-after', help='Run before/after comparison demo')
    subparsers.add_parser('status', help='Check training status')
    subparsers.add_parser('test', help='Run tests')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        from training.pbrl_training_loop import main as train_main
        train_args = []
        if args.resume:
            train_args.append('--resume')
        if args.iterations != 100:
            train_args.extend(['--iterations', str(args.iterations)])
        if args.quick:
            train_args.append('--quick')
        sys.argv = ['pbrl_training_loop.py'] + train_args
        train_main()
        
    elif args.command == 'demo':
        from demos.visual_demo import main as demo_main
        demo_main()
        
    elif args.command == 'before-after':
        from demos.before_after_demo import main as before_after_main
        before_after_main()
        
    elif args.command == 'status':
        from demos.check_training_status import main as status_main
        status_main()
        
    elif args.command == 'test':
        from tests.test_implementation import main as test_main
        test_main()
        
    else:
        parser.print_help()

if __name__ == '__main__':
    main()
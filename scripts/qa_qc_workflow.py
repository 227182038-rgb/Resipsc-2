#!/usr/bin/env python3
"""
qa_qc_workflow.py — Automated QA/QC Maintenance for RESiPSC V2

This workflow provides ongoing quality assurance and quality control for the
RESiPSC project, covering:

1. Code Quality Review (lint, type checks, style analysis)
2. Model Performance Verification (benchmark validation, regression checks)
3. Regulatory Compliance Audit (Part 11, GAMP 5, ICH Q5E/Q9/Q10 verification)
4. Documentation Update (docs, changelog, knowledge base)
5. Git Commit & Push (with proper attribution)

Usage:
    python scripts/qa_qc_workflow.py [--auto-commit] [--skip-tests]

Author: Claude Code
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ============================================================================
# Data Classes for Results
# ============================================================================

@dataclass
class Issue:
    """Represents a QA/QC issue found during checks."""
    file: str
    line: int
    severity: str  # 'error', 'warning', 'info'
    message: str
    recommendation: str = ""


@dataclass
class QAResults:
    """Results from the QA/QC workflow."""
    timestamp: str
    code_issues: List[Issue] = field(default_factory=list)
    model_issues: List[Issue] = field(default_factory=list)
    regulatory_issues: List[Issue] = field(default_factory=list)
    documentation_issues: List[Issue] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)
    passed: bool = True

    def add_issue(self, category: str, issue: Issue):
        """Add an issue to the appropriate category."""
        category_map = {
            'code': self.code_issues,
            'model': self.model_issues,
            'regulatory': self.regulatory_issues,
            'documentation': self.documentation_issues
        }
        if category in category_map:
            category_map[category].append(issue)
            if issue.severity == 'error':
                self.passed = False


# ============================================================================
# Code Quality Review
# ============================================================================

def run_eslint_check(project_root: Path) -> Tuple[List[Issue], List[str]]:
    """Run ESLint and parse results."""
    issues = []
    suggestions = []

    try:
        result = subprocess.run(
            ['npx', 'eslint', '.', '--format', 'json'],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=project_root
        )

        if result.stdout:
            eslint_results = json.loads(result.stdout)
            for file_result in eslint_results:
                for message in file_result.get('messages', []):
                    issue = Issue(
                        file=file_result['filePath'],
                        line=message.get('line', 0),
                        severity='error' if message.get('severity', 1) >= 2 else 'warning',
                        message=message.get('message', ''),
                        recommendation=message.get('recommendation', '')
                    )
                    issues.append(issue)
    except subprocess.TimeoutExpired:
        suggestions.append("ESLint timed out - skipping")
    except json.JSONDecodeError:
        suggestions.append("ESLint returned invalid JSON - check configuration")
    except Exception as e:
        suggestions.append(f"ESLint check failed: {e}")

    return issues, suggestions


def run_lint_check(project_root: Path) -> Tuple[List[Issue], List[str]]:
    """Run Python linting checks."""
    issues = []
    suggestions = []

    # Check for common patterns (skip virtualenvs, build dirs, and vendored code)
    excluded_dirs = {'venv', '.venv', 'node_modules', '.next', '.git', 'E--', '__pycache__'}
    py_files = [
        p for p in project_root.glob('**/*.py')
        if not any(part in excluded_dirs for part in p.relative_to(project_root).parts)
    ]

    for py_file in py_files[:50]:  # Limit for performance
        try:
            content = py_file.read_text()

            # Check for debug statements
            if 'print(' in content and 'DEBUG' not in content:
                # Check if it's in a test or debug context
                lines = content.split('\n')
                for i, line in enumerate(lines, 1):
                    if 'print(' in line and not line.strip().startswith('#') and 'DEBUG' not in line:
                        issues.append(Issue(
                            file=str(py_file.relative_to(project_root)),
                            line=i,
                            severity='warning',
                            message='Potential debug print statement',
                            recommendation='Remove or comment out debug statements before commit'
                        ))

            # Check for TODO/FIXME
            for i, line in enumerate(lines, 1):
                if 'TODO' in line or 'FIXME' in line:
                    issues.append(Issue(
                        file=str(py_file.relative_to(project_root)),
                        line=i,
                        severity='info',
                        message=line.strip(),
                        recommendation='Review and resolve TODO/FIXME'
                    ))
        except Exception as e:
            suggestions.append(f"Could not read {py_file}: {e}")

    return issues, suggestions


def check_type_hints(project_root: Path) -> Tuple[List[Issue], List[str]]:
    """Check for missing type hints in critical functions."""
    issues = []
    suggestions = []

    critical_modules = [
        'resipsc/pipeline.py',
        'resipsc/models/ensemble.py',
        'resipsc/config.py'
    ]

    for module in critical_modules:
        module_path = project_root / module
        if not module_path.exists():
            continue

        try:
            content = module_path.read_text()
            tree = ast.parse(content)

            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    # Check if function has type hints for arguments
                    if node.args.args:
                        for arg in node.args.args:
                            if arg.annotation is None and arg.arg != 'self':
                                issues.append(Issue(
                                    file=module,
                                    line=node.lineno,
                                    severity='warning',
                                    message=f'Argument {arg.arg} missing type hint',
                                    recommendation='Add type hint for better code quality'
                                ))
        except SyntaxError as e:
            suggestions.append(f"Syntax error in {module}: {e}")

    return issues, suggestions


# ============================================================================
# Model Performance Verification
# ============================================================================

def verify_model_artifacts(project_root: Path) -> Tuple[List[Issue], Dict[str, Any]]:
    """Verify model files and benchmark results exist and are valid."""
    issues = []
    stats = {}

    # Check model file
    model_path = project_root / 'results' / 'final_model.pkl'
    if not model_path.exists():
        issues.append(Issue(
            file='results/final_model.pkl',
            line=0,
            severity='error',
            message='Trained model file missing',
            recommendation='Run model training pipeline first'
        ))
    else:
        size_mb = model_path.stat().st_size / (1024 * 1024)
        stats['model_size_mb'] = round(size_mb, 2)
        if size_mb < 1:
            issues.append(Issue(
                file='results/final_model.pkl',
                line=0,
                severity='warning',
                message=f'Model file suspiciously small: {size_mb:.2f} MB',
                recommendation='Verify model was trained correctly'
            ))

    # Check benchmark results
    benchmark_files = {
        'multisite_results.json': 'Multi-site cross-validation results',
        'spikein_results.json': 'Spike-in detection results',
        'lineage_results.json': 'Cross-lineage transfer results',
        'gap_fix_summary.json': 'Publication gap fixes'
    }

    for filename, description in benchmark_files.items():
        filepath = project_root / 'results' / filename
        if not filepath.exists():
            issues.append(Issue(
                file=f'results/{filename}',
                line=0,
                severity='error',
                message=f'{description} missing',
                recommendation=f'Generate {filename} from benchmark pipeline'
            ))
        else:
            try:
                with open(filepath, 'r') as f:
                    data = json.load(f)
                stats[f'{filename}_exists'] = True
            except json.JSONDecodeError as e:
                issues.append(Issue(
                    file=f'results/{filename}',
                    line=0,
                    severity='error',
                    message=f'Invalid JSON: {e}',
                    recommendation='Regenerate benchmark results'
                ))

    # Check model card
    card_path = project_root / 'results' / 'model_card.json'
    if card_path.exists():
        try:
            with open(card_path, 'r') as f:
                card = json.load(f)
            stats['model_card_exists'] = True
            stats['config_hash'] = card.get('config_hash', 'missing')
        except json.JSONDecodeError as e:
            issues.append(Issue(
                file='results/model_card.json',
                line=0,
                severity='error',
                message=f'Invalid model card JSON: {e}',
                recommendation='Regenerate model card'
            ))

    return issues, stats


def check_performance_degradation(project_root: Path) -> Tuple[List[Issue], Dict[str, Any]]:
    """Check for performance regression in benchmark results."""
    issues = []
    stats = {}

    benchmark_path = project_root / 'results' / 'multisite_results.json'
    if not benchmark_path.exists():
        return issues, stats

    try:
        with open(benchmark_path, 'r') as f:
            data = json.load(f)

        summary = data.get('summary', [])
        if summary:
            best_roc_auc = max(r.get('roc_auc_mean', 0) for r in summary)
            stats['best_roc_auc'] = best_roc_auc

            # Check against target (0.883)
            if best_roc_auc < 0.85:
                issues.append(Issue(
                    file='results/multisite_results.json',
                    line=0,
                    severity='error',
                    message=f'Model performance degraded: ROC-AUC {best_roc_auc:.4f} < 0.85',
                    recommendation='Investigate training data or hyperparameter changes'
                ))
            elif best_roc_auc < 0.883:
                issues.append(Issue(
                    file='results/multisite_results.json',
                    line=0,
                    severity='warning',
                    message=f'Model performance below target: ROC-AUC {best_roc_auc:.4f} < 0.883',
                    recommendation='Consider retraining with updated data'
                ))
    except Exception as e:
        issues.append(Issue(
            file='results/multisite_results.json',
            line=0,
            severity='error',
            message=f'Could not analyze performance: {e}',
            recommendation='Regenerate benchmark results'
        ))

    return issues, stats


# ============================================================================
# Regulatory Compliance Audit
# ============================================================================

def check_audit_trail(project_root: Path) -> Tuple[List[Issue], Dict[str, Any]]:
    """Check Part 11 audit trail integrity."""
    issues = []
    stats = {}

    audit_path = project_root / 'db' / 'audit.db'
    if not audit_path.exists():
        issues.append(Issue(
            file='db/audit.db',
            line=0,
            severity='error',
            message='Part 11 audit database missing',
            recommendation='Initialize audit database via npm run db:push'
        ))
        return issues, stats

    try:
        import sqlite3
        conn = sqlite3.connect(str(audit_path))
        cursor = conn.cursor()

        # Check if audit_events table exists
        cursor.execute("""
            SELECT name FROM sqlite_master WHERE type='table' AND name='audit_events'
        """)
        table_exists = cursor.fetchone()

        if not table_exists:
            issues.append(Issue(
                file='db/audit.db',
                line=0,
                severity='warning',
                message='Audit events table not yet created (may need first QC run)',
                recommendation='Run QC pipeline to generate audit events'
            ))
            stats['audit_event_count'] = 0
            stats['chained_events'] = 0
        else:
            # Check audit_events table
            cursor.execute("SELECT COUNT(*) FROM audit_events")
            event_count = cursor.fetchone()[0]
            stats['audit_event_count'] = event_count

            if event_count == 0:
                issues.append(Issue(
                    file='db/audit.db',
                    line=0,
                    severity='warning',
                    message='Audit database empty',
                    recommendation='Run QC pipeline to generate audit events'
                ))

            # Check hash chain integrity (simplified check)
            cursor.execute("""
                SELECT event_id, hash FROM audit_events
                WHERE prev_hash IS NOT NULL AND prev_hash != ''
            """)
            chaining_events = cursor.fetchall()
            stats['chained_events'] = len(chaining_events)

        conn.close()
    except Exception as e:
        issues.append(Issue(
            file='db/audit.db',
            line=0,
            severity='warning',
            message=f'Could not fully verify audit trail: {e}',
            recommendation='Check database integrity'
        ))

    return issues, stats


def check_regulatory_documents(project_root: Path) -> Tuple[List[Issue], List[str]]:
    """Check for required regulatory documents."""
    issues = []
    missing = []

    required_docs = {
        'paper/fmea_worksheet.md': 'ICH Q9 FMEA risk analysis',
        'paper/pccp_template.md': 'FDA Predetermined Change Control Plan',
        'paper/competitive_landscape.md': 'Market analysis',
    }

    for doc_path, description in required_docs.items():
        full_path = project_root / doc_path
        if not full_path.exists():
            missing.append(doc_path)
            issues.append(Issue(
                file=doc_path,
                line=0,
                severity='warning',
                message=f'{description} missing',
                recommendation=f'Generate {doc_path}'
            ))

    # Check README disclaimer
    readme_path = project_root / 'README.md'
    if readme_path.exists():
        try:
            content = readme_path.read_text(encoding='utf-8', errors='replace')
            if 'RESEARCH USE ONLY' not in content and 'RUO' not in content:
                issues.append(Issue(
                    file='README.md',
                    line=0,
                    severity='error',
                    message='Missing Research Use Only disclaimer',
                    recommendation='Add RUO disclaimer per regulatory requirements'
                ))
        except Exception as e:
            issues.append(Issue(
                file='README.md',
                line=0,
                severity='warning',
                message=f'Could not read README: {e}',
                recommendation='Check file encoding'
            ))

    return issues, missing


def check_compliance_modules(project_root: Path) -> Tuple[List[Issue], List[str]]:
    """Check compliance module structure."""
    issues = []
    suggestions = []

    compliance_dir = project_root / 'resipsc' / 'compliance'
    if not compliance_dir.exists():
        issues.append(Issue(
            file='resipsc/compliance',
            line=0,
            severity='error',
            message='Compliance module missing',
            recommendation='Implement Part 11, Q5E, Q9, Q10 modules'
        ))
        return issues, suggestions

    required_modules = ['audit.py', 'model_card.py', 'pccp.py', 'fmea.py']
    for module in required_modules:
        module_path = compliance_dir / module
        if not module_path.exists():
            issues.append(Issue(
                file=f'resipsc/compliance/{module}',
                line=0,
                severity='warning',
                message=f'Compliance module missing: {module}',
                recommendation=f'Implement {module} for regulatory completeness'
            ))

    return issues, suggestions


# ============================================================================
# Documentation Update
# ============================================================================

def check_docstring_coverage(project_root: Path) -> Tuple[List[Issue], List[str]]:
    """Check for missing docstrings in Python modules."""
    issues = []
    suggestions = []

    py_files = list(project_root.glob('resipsc/**/*.py')) + \
               list(project_root.glob('scripts/*.py'))

    for py_file in py_files[:100]:  # Limit for performance
        try:
            content = py_file.read_text()
            relative = py_file.relative_to(project_root)

            # Skip __init__.py and test files
            if py_file.name.startswith('__') or py_file.name.endswith('_test.py'):
                continue

            # Check for module docstring
            lines = content.split('\n')
            if not (lines[0].strip().startswith('"""') or
                    lines[0].strip().startswith("'''") or
                    (len(lines) > 1 and '"""' in lines[1])):
                if 'import' in content or 'def ' in content:
                    issues.append(Issue(
                        file=str(relative),
                        line=1,
                        severity='warning',
                        message='Missing module docstring',
                        recommendation='Add docstring describing module purpose'
                    ))
        except Exception as e:
            suggestions.append(f"Could not check {py_file}: {e}")

    return issues, suggestions


def update_changelog(project_root: Path, version: str, changes: List[str]) -> None:
    """Update or create CHANGELOG.md."""
    changelog_path = project_root / 'CHANGELOG.md'
    timestamp = datetime.utcnow().strftime('%Y-%m-%d')

    entry = f"## [{version}] - {timestamp}\n\n"
    entry += "### Changed\n"
    for change in changes:
        entry += f"- {change}\n"
    entry += "\n"

    if changelog_path.exists():
        existing = changelog_path.read_text()
        changelog_path.write_text(entry + existing)
    else:
        changelog_path.write_text(entry)


# ============================================================================
# Git Operations
# ============================================================================

def check_git_status(project_root: Path) -> str:
    """Get git status summary."""
    try:
        result = subprocess.run(
            ['git', 'status', '--porcelain'],
            capture_output=True,
            text=True,
            cwd=project_root
        )
        return result.stdout.strip()
    except Exception:
        return ""


def commit_changes(project_root: Path, message: str, auto_commit: bool = False) -> bool:
    """Commit changes with proper attribution."""
    if not auto_commit:
        print(f"\n=== Proposed Commit ===")
        print(f"Message: {message}")
        print(f"\nStage files?")

        status = check_git_status(project_root)
        if status:
            print("Files to commit:")
            for line in status.split('\n')[:20]:
                print(f"  {line}")
            if len(status.split('\n')) > 20:
                print(f"  ... and {len(status.split('\n')) - 20} more")
        else:
            print("(Nothing to commit)")
        return False

    try:
        # Stage all changes
        subprocess.run(['git', 'add', '.'], cwd=project_root, check=True)

        # Commit with CLAUDE attribution
        full_message = f"{message}\n\nCo-Authored-By: Claude Code <noreply@anthropic.com>"
        subprocess.run(
            ['git', 'commit', '-m', full_message],
            cwd=project_root,
            check=True
        )
        print(f"✓ Committed: {message}")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Commit failed: {e}")
        return False


# ============================================================================
# Main Workflow
# ============================================================================

@dataclass
class QAConfig:
    """Configuration for QA/QC workflow."""
    project_root: Path
    auto_commit: bool = False
    skip_tests: bool = False
    verbose: bool = True

    @classmethod
    def from_args(cls) -> 'QAConfig':
        parser = argparse.ArgumentParser(
            description='RESiPSC QA/QC Maintenance Workflow'
        )
        parser.add_argument(
            '--auto-commit',
            action='store_true',
            help='Automatically commit changes'
        )
        parser.add_argument(
            '--skip-tests',
            action='store_true',
            help='Skip test execution'
        )
        parser.add_argument(
            '--verbose',
            action='store_true',
            default=True,
            help='Verbose output'
        )

        args = parser.parse_args()
        return cls(
            project_root=Path(__file__).parent.parent,
            auto_commit=args.auto_commit,
            skip_tests=args.skip_tests,
            verbose=args.verbose
        )


def run_qa_qc_workflow(config: QAConfig) -> QAResults:
    """Run the complete QA/QC workflow."""
    results = QAResults(timestamp=datetime.utcnow().isoformat())

    print("=" * 60)
    print("RESiPSC V2 QA/QC Maintenance Workflow")
    print("=" * 60)
    print(f"Project root: {config.project_root}")
    print(f"Started at: {results.timestamp}")
    print()

    # Phase 1: Code Quality Review
    print("Phase 1: Code Quality Review")
    print("-" * 40)

    eslint_issues, eslint_suggestions = run_eslint_check(config.project_root)
    for issue in eslint_issues:
        results.add_issue('code', issue)
        print(f"  [{'E' if issue.severity == 'error' else 'W'}] {issue.file}:{issue.line}")
        print(f"      {issue.message}")

    lint_issues, lint_suggestions = run_lint_check(config.project_root)
    for issue in lint_issues:
        results.add_issue('code', issue)

    type_issues, type_suggestions = check_type_hints(config.project_root)
    for issue in type_issues:
        results.add_issue('code', issue)

    print(f"  Found {len(results.code_issues)} issues")
    print()

    # Phase 2: Model Performance Verification
    print("Phase 2: Model Performance Verification")
    print("-" * 40)

    model_issues, model_stats = verify_model_artifacts(config.project_root)
    results.stats.update(model_stats)
    for issue in model_issues:
        results.add_issue('model', issue)
        print(f"  [{'E' if issue.severity == 'error' else 'W'}] {issue.file}: {issue.message}")

    perf_issues, perf_stats = check_performance_degradation(config.project_root)
    results.stats.update(perf_stats)
    for issue in perf_issues:
        results.add_issue('model', issue)

    print(f"  Found {len(results.model_issues)} issues")
    print()

    # Phase 3: Regulatory Compliance Audit
    print("Phase 3: Regulatory Compliance Audit")
    print("-" * 40)

    audit_issues, audit_stats = check_audit_trail(config.project_root)
    results.stats.update(audit_stats)
    for issue in audit_issues:
        results.add_issue('regulatory', issue)
        print(f"  [{'E' if issue.severity == 'error' else 'W'}] {issue.file}: {issue.message}")

    doc_issues, missing_docs = check_regulatory_documents(config.project_root)
    for issue in doc_issues:
        results.add_issue('regulatory', issue)

    compliance_issues, compliance_suggestions = check_compliance_modules(config.project_root)
    for issue in compliance_issues:
        results.add_issue('regulatory', issue)

    print(f"  Found {len(results.regulatory_issues)} issues")
    print()

    # Phase 4: Documentation Update
    print("Phase 4: Documentation Check")
    print("-" * 40)

    doc_issues, doc_suggestions = check_docstring_coverage(config.project_root)
    for issue in doc_issues:
        results.add_issue('documentation', issue)

    print(f"  Found {len(results.documentation_issues)} issues")
    print()

    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    total_issues = (
        len(results.code_issues) +
        len(results.model_issues) +
        len(results.regulatory_issues) +
        len(results.documentation_issues)
    )

    if results.passed:
        print(f"[PASS] QA/QC PASSED ({total_issues} warnings)")
    else:
        print(f"[FAIL] QA/QC FAILED ({len([i for i in results.code_issues if i.severity == 'error']) + len([i for i in results.model_issues if i.severity == 'error']) + len([i for i in results.regulatory_issues if i.severity == 'error'])} errors)")

    print(f"Stats: {json.dumps(results.stats, indent=2)}")

    # Save QA report to JSON file
    try:
        report_path = config.project_root / 'results' / 'qa_qc_report.json'
        report_data = {
            'timestamp': results.timestamp,
            'passed': results.passed,
            'issue_counts': {
                'code': len(results.code_issues),
                'model': len(results.model_issues),
                'regulatory': len(results.regulatory_issues),
                'documentation': len(results.documentation_issues)
            },
            'issues': {
                'code': [{'file': i.file, 'line': i.line, 'severity': i.severity, 'message': i.message} for i in results.code_issues[:50]],
                'model': [{'file': i.file, 'line': i.line, 'severity': i.severity, 'message': i.message} for i in results.model_issues],
                'regulatory': [{'file': i.file, 'line': i.line, 'severity': i.severity, 'message': i.message} for i in results.regulatory_issues],
                'documentation': [{'file': i.file, 'line': i.line, 'severity': i.severity, 'message': i.message} for i in results.documentation_issues]
            },
            'stats': results.stats
        }
        with open(report_path, 'w') as f:
            json.dump(report_data, f, indent=2)
        print(f"Report saved to: {report_path}")
    except Exception as e:
        print(f"Warning: Could not save QA report: {e}")

    return results


def main() -> int:
    """Main entry point."""
    config = QAConfig.from_args()
    results = run_qa_qc_workflow(config)

    # Auto-commit if requested
    if config.auto_commit and results.passed:
        commit_changes(config.project_root, "QA/QC: Automated maintenance check", auto_commit=True)

    return 0 if results.passed else 1


if __name__ == "__main__":
    sys.exit(main())
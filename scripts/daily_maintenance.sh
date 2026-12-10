#!/bin/bash
# RESiPSC V2 Daily Maintenance Script
# Runs at 02:00 UTC daily for continuous monitoring

set -e

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="$PROJECT_ROOT/results/logs"
DATE=$(date -u +"%Y%m%d")

mkdir -p "$LOG_DIR"

echo "========================================" | tee -a "$LOG_DIR/maintenance_$DATE.log"
echo "RESiPSC V2 Daily Maintenance" | tee -a "$LOG_DIR/maintenance_$DATE.log"
echo "Started: $(date -u '+%Y-%m-%d %H:%M:%S UTC')" | tee -a "$LOG_DIR/maintenance_$DATE.log"
echo "========================================" | tee -a "$LOG_DIR/maintenance_$DATE.log"

# Change to project directory
cd "$PROJECT_ROOT"

# Run QA/QC Workflow
echo "" | tee -a "$LOG_DIR/maintenance_$DATE.log"
echo "Running QA/QC Workflow..." | tee -a "$LOG_DIR/maintenance_$DATE.log"
python scripts/qa_qc_workflow.py --skip-tests 2>&1 | tee -a "$LOG_DIR/maintenance_$DATE.log"

QA_EXIT=$?

# Check for performance regression
echo "" | tee -a "$LOG_DIR/maintenance_$DATE.log"
echo "Checking for performance issues..." | tee -a "$LOG_DIR/maintenance_$DATE.log"
if [ -f "results/qa_qc_report.json" ]; then
    BEST_ROCAUC=$(python3 -c "import json; print(json.load(open('results/qa_qc_report.json'))['stats'].get('best_roc_auc', 0))" 2>/dev/null || echo "0")
    if (( $(echo "$BEST_ROCAUC < 0.85" | bc -l 2>/dev/null || echo 0) )); then
        echo "WARNING: Performance regression detected (ROC-AUC: $BEST_ROCAUC)" | tee -a "$LOG_DIR/maintenance_$DATE.log"
        # Create alert file for GitHub Actions to detect
        echo "performance_regression" > "$PROJECT_ROOT/.maintenance_alert"
        echo "\"$DATE\"" >> "$PROJECT_ROOT/.maintenance_alert"
        echo "\"roc_auc: $BEST_ROCAUC\"" >> "$PROJECT_ROOT/.maintenance_alert"
        echo "false" >> "$PROJECT_ROOT/.maintenance_alert"
    else
        echo "Performance OK (ROC-AUC: $BEST_ROCAUC)" | tee -a "$LOG_DIR/maintenance_$DATE.log"
        rm -f "$PROJECT_ROOT/.maintenance_alert"
    fi
fi

# Update QA log
if [ -f "qa_log.md" ]; then
    TIMESTAMP=$(date -u '+%Y-%m-%d %H:%M:%S UTC')
    STATUS="PASS"
    [ $QA_EXIT -ne 0 ] && STATUS="FAIL"
    echo "- $TIMESTAMP: QA/QC $STATUS (ROC-AUC: $BEST_ROCAUC)" >> "$PROJECT_ROOT/qa_log.md"
else
    TIMESTAMP=$(date -u '+%Y-%m-%d %H:%M:%S UTC')
    STATUS="PASS"
    [ $QA_EXIT -ne 0 ] && STATUS="FAIL"
    cat > "$PROJECT_ROOT/qa_log.md" << EOF
# QA Log

- $TIMESTAMP: QA/QC $STATUS (ROC-AUC: $BEST_ROCAUC)
EOF
fi

# Cleanup old logs (keep last 30 days)
find "$LOG_DIR" -name "maintenance_*.log" -mtime +30 -delete 2>/dev/null || true

echo "" | tee -a "$LOG_DIR/maintenance_$DATE.log"
echo "Completed: $(date -u '+%Y-%m-%d %H:%M:%S UTC')" | tee -a "$LOG_DIR/maintenance_$DATE.log"
echo "Exit code: $QA_EXIT" | tee -a "$LOG_DIR/maintenance_$DATE.log"

exit $QA_EXIT
#!/bin/bash
# Monitor GA optimization job progress

echo "============================================================================"
echo "GA OPTIMIZATION MONITOR"
echo "============================================================================"
echo ""

# Get job ID from argument or find most recent
if [ $# -ge 1 ]; then
    JOB_ID=$1
else
    # Find most recent ga_100gen job
    JOB_ID=$(squeue -u $USER -n ga_100gen --format="%i" --noheader | head -1)
    if [ -z "$JOB_ID" ]; then
        echo "No running ga_100gen job found. Checking recent jobs..."
        JOB_ID=$(sacct -u $USER -n ga_100gen --format=JobID --noheader | head -1 | tr -d ' ')
    fi
fi

if [ -z "$JOB_ID" ]; then
    echo "❌ No job ID found. Specify manually: ./monitor_ga.sh <job_id>"
    exit 1
fi

echo "Monitoring Job ID: $JOB_ID"
echo ""

# Check job status
echo "Job Status:"
echo "----------"
squeue -j $JOB_ID -o "%.18i %.9P %.20j %.8u %.2t %.10M %.6D %R" 2>/dev/null || \
    sacct -j $JOB_ID --format=JobID,JobName,State,Elapsed,AllocCPUS,MaxRSS --noheader | head -1

echo ""
echo "============================================================================"
echo ""

# Check for output file
OUTPUT_FILE="logs/ga_100gen_${JOB_ID}.out"
ERROR_FILE="logs/ga_100gen_${JOB_ID}.err"

if [ -f "$OUTPUT_FILE" ]; then
    echo "Output file: $OUTPUT_FILE"
    echo "Size: $(du -h $OUTPUT_FILE | cut -f1)"
    echo ""
    echo "Last 30 lines of output:"
    echo "------------------------"
    tail -30 "$OUTPUT_FILE"
    echo ""

    # Extract generation progress if available
    if grep -q "Generation" "$OUTPUT_FILE"; then
        echo "Progress:"
        echo "---------"
        grep "Generation" "$OUTPUT_FILE" | tail -5
        echo ""
    fi

    # Check for best objective
    if grep -q "objective" "$OUTPUT_FILE"; then
        echo "Best objective found so far:"
        echo "---------------------------"
        grep -i "best.*objective" "$OUTPUT_FILE" | tail -3
        echo ""
    fi
else
    echo "Output file not yet created: $OUTPUT_FILE"
    echo "(Job may still be queued or just starting)"
    echo ""
fi

if [ -f "$ERROR_FILE" ] && [ -s "$ERROR_FILE" ]; then
    echo "⚠️  Error file has content:"
    echo "-------------------------"
    tail -20 "$ERROR_FILE"
    echo ""
fi

echo "============================================================================"
echo "Commands:"
echo "============================================================================"
echo ""
echo "  Watch output live:   tail -f $OUTPUT_FILE"
echo "  Cancel job:          scancel $JOB_ID"
echo "  Full job info:       scontrol show job $JOB_ID"
echo "  Check results:       ls -lh results/global_optimization/final/"
echo ""

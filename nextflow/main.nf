#!/usr/bin/env nextflow
nextflow.enable.dsl = 2

params.input      = "${projectDir}/../data/pbmc3k_raw.h5ad"
params.batch_id   = "NF_BATCH_001"
params.model      = "${projectDir}/../results/final_model.pkl"
params.outdir     = "${projectDir}/../results/nextflow_out"
params.max_cells  = 100000
params.chunk_size = 2000

process STREAMING_QC {
    tag "${params.batch_id}"
    publishDir "${params.outdir}", mode: 'copy'

    input:
    path input_file
    path model_pkl

    output:
    path "${params.batch_id}_qc_report.json", emit: report_json

    script:
    """
    ${params.python_bin} "${projectDir}/../scripts/qc_fast.py" \
        --input "${input_file}" \
        --batch-id "${params.batch_id}" \
        --model "${model_pkl}" \
        --max-cells ${params.max_cells} \
        --chunk-size ${params.chunk_size} \
        --no-cal \
        --save 0 > "${params.batch_id}_qc_report.json"
    """
}

process RENDER_PDF {
    tag "${params.batch_id}"
    publishDir "${params.outdir}", mode: 'copy'

    input:
    path report_json

    output:
    path "${params.batch_id}_qc_report.pdf", emit: report_pdf

    script:
    """
    ${params.python_bin} "${projectDir}/../scripts/render_qc_pdf.py" \
        --report "${report_json}" \
        --out "${params.batch_id}_qc_report.pdf"
    """
}

process VERIFY_AUDIT_CHAIN {
    publishDir "${params.outdir}", mode: 'copy'

    output:
    path "audit_verification.json", emit: audit_json

    script:
    """
    ${params.python_bin} "${projectDir}/../scripts/audit_api.py" --limit 25 > audit_verification.json
    """
}

workflow {
    in_ch = Channel.fromPath(params.input, checkIfExists: true)
    mdl_ch = Channel.fromPath(params.model, checkIfExists: true)
    qc_out = STREAMING_QC(in_ch, mdl_ch)
    RENDER_PDF(qc_out.report_json)
    VERIFY_AUDIT_CHAIN()
}

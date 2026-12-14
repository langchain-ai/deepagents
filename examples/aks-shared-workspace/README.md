# AKS Shared-Workspace PR Review Fleet

Run parallel specialist [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview) on Azure Kubernetes Service (AKS) backed by a single `ReadWriteMany` (RWX) [Azure Files](https://learn.microsoft.com/azure/aks/azure-files-csi) SSD (NFS 4.1) persistent volume.

Specialist reviewer pods inspect one shared repository checkout under `/workspace/` and write individual findings to `/reviews/review-<role>.md`. After the reviewers complete, a lead synthesizer pod reads all reports from `/reviews/` and compiles `/reviews/FINAL_PR_SUMMARY.md` without requiring intermediate object-storage upload/download glue.

## Architecture

```mermaid
graph LR
    subgraph AKS["AKS Cluster (Multi-Node)"]
        R1["Reviewer Job: security (UID 1000)"]
        R2["Reviewer Job: auth (UID 1000)"]
        RN["Reviewer Jobs: performance / tests"]
        SYN["Lead Synthesizer Job (UID 1000)"]
    end

    subgraph PVC["Azure Files SSD (NFS 4.1 · RWX PVC)"]
        WS["/workspace/ (Shared Repo)"]
        REV["/reviews/ (review-*.md + FINAL_PR_SUMMARY.md)"]
        MEM["/memories/ (Persistent Notes)"]
    end

    R1 -->|CompositeBackend| WS
    R2 -->|CompositeBackend| WS
    RN -->|CompositeBackend| WS
    R1 --> REV
    R2 --> REV
    RN --> REV
    SYN -->|Reads all reports| REV
    SYN --> MEM
```

## Storage routing (`CompositeBackend`)

`agent.py` wraps `FilesystemBackend` inside `CompositeBackend`:

- **`default=StateBackend()`**: Keeps internal Deep Agents artifacts (`/large_tool_results/`, `/conversation_history/`) ephemeral in graph state rather than mixing them into shared project directories.
- **`/workspace/`, `/reviews/`, `/memories/`**: Routed to subdirectories on the mounted Azure Files RWX volume with `virtual_mode=True`.
- **Container image + pod-local `/tmp`**: Python dependencies are baked into the container image (`Dockerfile`), and `/tmp` is backed by an ephemeral `emptyDir` so dependency trees and temporary build artifacts stay off NFS.

## Security posture

All Kubernetes Jobs run hardened non-root containers:

- `automountServiceAccountToken: false`
- `runAsNonRoot: true`, `runAsUser: 1000`, `runAsGroup: 1000`, `fsGroup: 1000`
- `allowPrivilegeEscalation: false` with `capabilities.drop: ["ALL"]`
- Read-only filesystem inspection via `FilesystemBackend(..., virtual_mode=True)` (no host shell execution enabled; for untrusted code execution, pair with a [sandbox backend](https://docs.langchain.com/oss/python/deepagents/sandboxes)).

## Prerequisites

- An AKS cluster with the [Azure Files CSI driver](https://learn.microsoft.com/azure/aks/azure-files-csi) enabled (Kubernetes 1.35 or later for `PremiumV2_LRS` SSD Provisioned v2 shares, or `Premium_LRS` on earlier versions).
- A container registry (such as Azure Container Registry) reachable by your AKS cluster.
- An LLM API key stored in a Kubernetes Secret (`deepagents-llm-credentials`).

## Quick start

### 1. Provision the Azure Files RWX volume

```bash
kubectl apply -f k8s/storage-azure-files.yaml
kubectl wait --for=jsonpath='{.status.phase}'=Bound pvc/deepagents-shared-workspace --timeout=180s
```

### 2. Build and push the container image

```bash
docker build -t <your-acr>/deepagents-aks-workspace:latest .
docker push <your-acr>/deepagents-aks-workspace:latest
```

### 3. Create the LLM credentials secret and seed `/workspace/`

```bash
kubectl create secret generic deepagents-llm-credentials \
  --from-literal=ANTHROPIC_API_KEY="sk-ant-..."
```

Populate `sessions/pr-101/workspace/` on the PVC with the repository checkout to review (for example, from your CI runner or an init job).

### 4. Run the parallel reviewers and lead synthesizer

Update the image reference in `k8s/reviewer-jobs.yaml` and `k8s/synthesizer-job.yaml`, run the specialist reviewers, wait for completion, and then run the synthesizer:

```bash
kubectl apply -f k8s/reviewer-jobs.yaml
kubectl wait --for=condition=complete job/deepagent-reviewer-security job/deepagent-reviewer-auth --timeout=300s

kubectl apply -f k8s/synthesizer-job.yaml
kubectl wait --for=condition=complete job/deepagent-lead-synthesizer --timeout=300s
kubectl logs job/deepagent-lead-synthesizer
```

## Local tests

Run the unit tests locally without network or AKS credentials:

```bash
pytest -q
```

## Cleanup

```bash
kubectl delete -f k8s/synthesizer-job.yaml
kubectl delete -f k8s/reviewer-jobs.yaml
kubectl delete -f k8s/storage-azure-files.yaml
```

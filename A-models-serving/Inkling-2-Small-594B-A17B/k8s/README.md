# Inkling 2 Small on Kubernetes with KServe and FSx for Lustre

This folder serves Inkling 2 Small on Amazon EKS (AWS's managed Kubernetes). The
weights sit on a shared high-speed file system, Amazon FSx for Lustre, and are
copied there once, before any server starts. KServe then mounts that file
system into each vLLM server.

**Status: written and checked locally, never run on a cluster.** The commands in
each manifest's script were run here with stand-ins for vLLM, the AWS CLI and
Hugging Face, and `python k8s/check_manifests.py` confirms the Kubernetes
command matches the recipes. Nothing has been applied to a real cluster; see
"What is not yet confirmed" at the end.

## What you are building

```
   S3 bucket (or Hugging Face)                      you, with curl or the smoke test
            │  once: Job "load-weights"                        │
            ▼  copies + checks every hash                      ▼
   ┌──────────────────────────┐   mounted read-only   ┌─────────────────────┐
   │ FSx for Lustre           │ ────────────────────► │ pod: vLLM           │
   │ 1.2 TiB shared file sys. │   at /mnt/models      │ 4 or 8 GPUs         │
   │ (PVC "inkling-weights")  │                       │ (InferenceService)  │
   └──────────────────────────┘                       └─────────────────────┘
        always on, CPU side                             GPU node, on only when needed
```

A cold start reads the weights from FSx for Lustre, in the same availability
zone, at about 600 MB/s. It never downloads from S3 or Hugging Face.

## The words used here

| Word | Meaning |
|---|---|
| **Cluster** | A set of machines managed by Kubernetes. EKS runs the control part for you. |
| **Node** | One machine (an EC2 instance) in the cluster. A **node group** is a set of identical nodes that can be scaled up and down. |
| **Pod** | One running copy of a program: one or more containers started together on one node. |
| **Manifest** | A YAML file describing something you want to exist. `kubectl apply -f file.yaml` sends it to the cluster, which then makes it so. |
| **Namespace** | A folder for objects. Everything here is in the namespace `inkling`, so most commands have `-n inkling`. |
| **Deployment** | "Keep N copies of this pod running." If the pod dies, it is started again. |
| **Service** | A stable name and address inside the cluster for reaching a pod. |
| **Job** | "Run this pod once, until it finishes." Used here to load the weights. |
| **PersistentVolumeClaim (PVC)** | A request for storage that outlives pods. A **StorageClass** says how to create it; here it creates an FSx for Lustre file system. |
| **CSI driver** | The plugin that lets Kubernetes create and mount a kind of storage. Here: the FSx CSI driver. |
| **KServe** | An add-on for Kubernetes made for serving models. You describe a model server in one small object and it creates the Deployment, Service and storage mounts. |
| **ServingRuntime** | KServe's description of how to run a model server: image, command, port. |
| **InferenceService** | KServe's "run this model with that runtime on this hardware". This is what actually starts vLLM. |
| **Storage initializer** | The part of KServe that gets the model into the pod. For an `s3://` address it downloads the model into the pod on every start, which for 394 GB is slow and repeated. For a `pvc://` address it mounts the volume directly and copies nothing. This setup uses `pvc://`, and a Job does the one-time copy. |

## Files

| File | What it is | Step |
|---|---|---|
| `cluster.yaml` | The EKS cluster and its node groups, for `eksctl` | 2 |
| `01-namespace.yaml` | The `inkling` namespace | 4 |
| `02-fsx-storageclass.yaml` | How to create the FSx for Lustre file system | 4 |
| `03-weights-pvc.yaml` | The request that creates it (1.2 TiB) | 4 |
| `04-load-weights-from-s3.yaml` | Job: copy the weights from your S3 bucket and check them | 6 |
| `04-load-weights-from-hf.yaml` | Job: download them from Hugging Face and check them | 6 |
| `05-servingruntime.yaml` | How to run vLLM for Inkling | 7 |
| `06-inkling-2-small-*.yaml` | One InferenceService per hardware case | 8 |
| `check_manifests.py` | Checks the manifests against the recipes, locally | any time |

The three hardware cases are the same as the recipes:

| InferenceService | Node type | GPUs used | Context |
|---|---|---|---|
| `inkling-2-small-h200-tp4` | `p5en.48xlarge` (8 × H200) | 4 | 131,072 |
| `inkling-2-small-b200-tp4` | `p6-b200.48xlarge` (8 × B200) | 4 | 262,144 |
| `inkling-2-small-b200-tp8` | `p6-b200.48xlarge` (8 × B200) | 8 | 1,048,576 |

GB200 is not offered as single nodes on AWS (only inside 36- or 72-GPU
UltraServers), so there is no GB200 case here either.

## What costs money

| Thing | Billed | From step | Stops when |
|---|---|---|---|
| EKS cluster control plane | per hour | 2 | the cluster is deleted |
| 2 CPU nodes (`m7i.2xlarge`) | per hour | 2 | the cluster is deleted |
| FSx for Lustre, 1.2 TiB | per month, around the clock | 4 | the PVC is deleted |
| S3 storage for the bucket copy | per month | already, if you ran `mirror` | you delete the objects |
| GPU node | per hour, **by far the largest** | 8 | the GPU node group is scaled to 0 |

Steps 1 to 7 cost only the first three rows. The GPU node starts in step 8.
Check current prices for your region before starting; none are quoted here.

---

## Step 1. Install the tools (free)

You need four command-line tools. On Windows, run everything in this guide in
**Git Bash**, not PowerShell.

| Tool | What it is for | Install |
|---|---|---|
| `aws` | Talks to AWS | https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html |
| `eksctl` | Creates EKS clusters | https://eksctl.io/installation/ |
| `kubectl` | Talks to Kubernetes | https://kubernetes.io/docs/tasks/tools/ |
| `helm` | Installs add-ons into Kubernetes | https://helm.sh/docs/intro/install/ |

Log in to AWS and check the tools:

```bash
aws configure                 # access key, secret key, region (e.g. us-east-1)
aws sts get-caller-identity   # shows your account: confirms the login works
eksctl version && kubectl version --client && helm version
```

Set the names used by every later step. Use the same region and zone as in
`cluster.yaml`:

```bash
export CLUSTER=inkling
export AWS_REGION=us-east-1
export AZ=us-east-1a          # the zone of the GPU nodes and the file system
export ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
```

These variables live in your terminal session. If you open a new terminal, run
the four `export` lines again.

**Before going on, make sure you can get GPU nodes.** These instance types are
scarce:

- Your account needs enough quota for "Running On-Demand P instances" in the
  region: 192 vCPUs for one node. Request it in the Service Quotas console.
- Even with quota, on-demand capacity is often unavailable. The usual way is to
  buy a **Capacity Block for ML** (a reservation for fixed dates) in the EC2
  console, then put its id in `cluster.yaml` where the commented lines show.
  The block's availability zone must be the zone you use here.

## Step 2. Create the cluster (billing starts: control plane and 2 CPU nodes)

Open `cluster.yaml`, set the region and zones, delete the GPU node group you
will not use, then:

```bash
eksctl create cluster -f k8s/cluster.yaml     # about 20 minutes
```

This creates the network, the cluster, two CPU nodes, and the GPU node groups
with **zero** nodes. It also points `kubectl` at the new cluster.

Check:

```bash
kubectl get nodes             # two nodes, STATUS Ready
```

## Step 3. Install the FSx for Lustre driver (free)

Kubernetes cannot create an FSx file system by itself; the FSx CSI driver does
that. The driver needs permission to call AWS, which it gets through an IAM
role:

```bash
eksctl create iamserviceaccount \
    --name fsx-csi-controller-sa \
    --namespace kube-system \
    --cluster $CLUSTER \
    --role-name AmazonEKS_FSx_CSI_DriverRole \
    --role-only \
    --attach-policy-arn arn:aws:iam::aws:policy/AmazonFSxFullAccess \
    --approve

aws eks create-addon \
    --cluster-name $CLUSTER \
    --addon-name aws-fsx-csi-driver \
    --service-account-role-arn arn:aws:iam::$ACCOUNT_ID:role/AmazonEKS_FSx_CSI_DriverRole
```

Check (repeat until all pods are `Running`, about a minute):

```bash
kubectl get pods -n kube-system | grep fsx        # one controller pod and one per node
```

## Step 4. Create the file system (billing starts: FSx for Lustre)

The file system must be reachable from the nodes. Find the cluster's network,
pick the private subnet in your zone, and create a security group (a firewall
rule set) that lets the nodes talk to Lustre on its ports, 988 and 1018-1023:

```bash
VPC_ID=$(aws eks describe-cluster --name $CLUSTER \
    --query cluster.resourcesVpcConfig.vpcId --output text)
CLUSTER_SG=$(aws eks describe-cluster --name $CLUSTER \
    --query cluster.resourcesVpcConfig.clusterSecurityGroupId --output text)

export SUBNET_ID=$(aws ec2 describe-subnets \
    --filters Name=vpc-id,Values=$VPC_ID Name=availability-zone,Values=$AZ \
              Name=tag:kubernetes.io/role/internal-elb,Values=1 \
    --query 'Subnets[0].SubnetId' --output text)

export FSX_SECURITY_GROUP=$(aws ec2 create-security-group \
    --group-name inkling-fsx --description "FSx for Lustre for Inkling weights" \
    --vpc-id $VPC_ID --query GroupId --output text)

for SOURCE in $CLUSTER_SG $FSX_SECURITY_GROUP; do      # from the nodes, and between file servers
  for PORTS in 988 1018-1023; do
    aws ec2 authorize-security-group-ingress --group-id $FSX_SECURITY_GROUP \
        --protocol tcp --port $PORTS --source-group $SOURCE
  done
done

echo "subnet $SUBNET_ID, security group $FSX_SECURITY_GROUP"   # both must be non-empty, not "None"
```

Now create the namespace, the StorageClass (free, it only describes), and the
claim (this is what creates the file system):

```bash
kubectl apply -f k8s/01-namespace.yaml
envsubst < k8s/02-fsx-storageclass.yaml | kubectl apply -f -
kubectl apply -f k8s/03-weights-pvc.yaml
```

`envsubst` replaces `${SUBNET_ID}` and `${FSX_SECURITY_GROUP}` in the file with
the values you just exported.

Check (it takes 10 to 15 minutes to go from `Pending` to `Bound`; press Ctrl+C
to stop watching):

```bash
kubectl get pvc -n inkling -w
```

If it stays `Pending`, see why with `kubectl describe pvc inkling-weights -n inkling`
(the events at the bottom).

## Step 5. Install KServe (free)

KServe 0.21 needs cert-manager and a network gateway, and has an install script
that sets up all of it in **Standard** mode. Standard mode uses plain Kubernetes
Deployments and Services; the other mode, Knative, adds scale-to-zero, which is
not useful when a cold start takes this long. Download the script, read it, and
run it:

```bash
curl -fsSL -o /tmp/kserve-install.sh \
    https://github.com/kserve/kserve/releases/download/v0.21.0/kserve-standard-mode-full-install-with-manifests.sh
less /tmp/kserve-install.sh        # see what it will install; q to quit
bash /tmp/kserve-install.sh
```

Check:

```bash
kubectl get pods -n kserve                         # the controller, Running
kubectl get crd | grep serving.kserve.io           # lists inferenceservices and servingruntimes
```

## Step 6. Load the weights into the file system (CPU only)

A Job copies the pinned revision into the file system and checks every file's
hash. It then writes a `.verified` marker; the server refuses to start without
it. Pick **one** option.

### Option A: from your S3 bucket

Use this if the bucket holds the copy that `modal run serve.py::mirror` made
(the files plus `SHA256SUMS`). In-region S3 to FSx transfer is fast and has no
transfer fee.

The Job's pod needs permission to read the bucket. EKS Pod Identity gives a
pod an IAM role without storing keys. Create a role that may only read your
bucket, and link it to the Job's service account:

```bash
export WEIGHTS_URI=s3://<bucket>/thinkingmachines/Inkling-2-Small/885d78bf
BUCKET=$(echo $WEIGHTS_URI | cut -d/ -f3)

cat > /tmp/trust.json <<'EOF'
{"Version": "2012-10-17", "Statement": [{"Effect": "Allow",
  "Principal": {"Service": "pods.eks.amazonaws.com"},
  "Action": ["sts:AssumeRole", "sts:TagSession"]}]}
EOF
cat > /tmp/read-weights.json <<EOF
{"Version": "2012-10-17", "Statement": [
  {"Effect": "Allow", "Action": "s3:ListBucket", "Resource": "arn:aws:s3:::$BUCKET"},
  {"Effect": "Allow", "Action": "s3:GetObject", "Resource": "arn:aws:s3:::$BUCKET/*"}]}
EOF
aws iam create-role --role-name inkling-weights-reader \
    --assume-role-policy-document file:///tmp/trust.json
aws iam put-role-policy --role-name inkling-weights-reader \
    --policy-name read-weights --policy-document file:///tmp/read-weights.json
aws eks create-pod-identity-association --cluster-name $CLUSTER \
    --namespace inkling --service-account weights-loader \
    --role-arn arn:aws:iam::$ACCOUNT_ID:role/inkling-weights-reader
```

Start the Job:

```bash
envsubst '${WEIGHTS_URI}' < k8s/04-load-weights-from-s3.yaml | kubectl apply -f -
```

### Option B: from Hugging Face

Use this if you have no bucket copy. It needs no AWS permissions:

```bash
kubectl apply -f k8s/04-load-weights-from-hf.yaml
```

### Watch it (both options)

```bash
kubectl logs -n inkling job/load-weights -f       # copying, then one "ok" per file
kubectl get job -n inkling load-weights           # COMPLETIONS 1/1 when done
```

It ends with `All hashes match`. If it fails, the log names the files; apply
the same manifest again after `kubectl delete job -n inkling load-weights`. Only
missing or damaged files are fetched again.

## Step 7. Create the API key and the runtime (free)

Without a key, anyone who can reach the server can use it. Create one as a
Secret (Kubernetes' store for sensitive values) and keep a copy:

```bash
export VLLM_API_KEY=$(openssl rand -hex 32)
echo "$VLLM_API_KEY"
kubectl create secret generic vllm-api-key -n inkling \
    --from-literal=VLLM_API_KEY="$VLLM_API_KEY"
```

Then the runtime, which describes how to run vLLM but starts nothing:

```bash
kubectl apply -f k8s/05-servingruntime.yaml
kubectl get servingruntime -n inkling
```

## Step 8. Start a GPU node and the server (billing starts: GPUs)

Pick a case and set its names:

```bash
export SERVICE=inkling-2-small-b200-tp4     # or -b200-tp8, or inkling-2-small-h200-tp4
export GPU_GROUP=gpu-b200                   # gpu-h200 for the h200 case
```

Start one GPU node. **It is billed from now until you scale it back to 0**:

```bash
eksctl scale nodegroup --cluster $CLUSTER --name $GPU_GROUP --nodes 1
kubectl get nodes -l workload=inkling -w          # wait for STATUS Ready, then Ctrl+C
kubectl describe node -l workload=inkling | grep nvidia.com/gpu    # should show 8
```

If `nvidia.com/gpu` does not appear, the NVIDIA device plugin is not running;
see Troubleshooting.

Start the server:

```bash
kubectl apply -f k8s/06-$SERVICE.yaml
```

Watch it start. Loading 394 GB takes many minutes; the startup probe allows up
to an hour:

```bash
kubectl get pods -n inkling -w                    # ContainerCreating, then Running 0/1, then 1/1
kubectl logs -n inkling -l serving.kserve.io/inferenceservice=$SERVICE -c kserve-container -f
kubectl get inferenceservice -n inkling           # READY True when it can serve
```

In the log, check three things:

- The line starting `command: vllm serve /mnt/models --tensor-parallel-size ...`
  shows the GPU count and context length of the case you picked. If it shows
  the defaults (4 and 131072) for another case, the InferenceService's `env`
  did not reach the container; see "What is not yet confirmed".
- vLLM's "GPU KV cache size" line: the real room for context.
- No CUDA driver error. The nightly vLLM image is built for CUDA 13.2. Check
  the driver with
  `kubectl exec -n inkling deploy/$SERVICE-predictor -c kserve-container -- nvidia-smi`.

While it loads, KServe may report the Deployment as not progressing after 10
minutes. That is only a status message; the pod keeps loading.

## Step 9. Test it

The server is reachable only inside the cluster. `kubectl port-forward` opens a
tunnel from your machine to it. Leave this running in one terminal:

```bash
kubectl get svc -n inkling                        # find the service; normally <name>-predictor
kubectl port-forward -n inkling svc/$SERVICE-predictor 8000:80
```

In a second terminal, from the Inkling folder:

```bash
export VLLM_API_KEY=<the key from step 7>
python scripts/smoke_test.py --url http://localhost:8000 --model $SERVICE --tools
python scripts/chat.py --url http://localhost:8000 --model $SERVICE
```

The model name is the InferenceService's name. For benchmarks, run
`URL=http://localhost:8000 bash scripts/benchmark.sh` from a Linux machine with
vLLM installed (see the main README's Benchmark section).

To reach the server from outside the cluster without a tunnel, you would give
it a public address through the gateway KServe installed. That is a separate
piece of work (DNS, TLS, who may connect) and is not set up here.

## Step 10. Stop, and delete everything

Stop paying for GPUs as soon as you are done. The first two commands are the
ones that matter for cost:

```bash
kubectl delete -f k8s/06-$SERVICE.yaml                               # stop the server
eksctl scale nodegroup --cluster $CLUSTER --name $GPU_GROUP --nodes 0   # GPU billing stops
kubectl get nodes -l workload=inkling                                # "No resources found"
```

The cluster, the CPU nodes and the file system keep running and billing. The
weights stay in the file system, so starting again is step 8 only.

To delete everything, **do it in this order**. Deleting the claim deletes the
file system; if you delete the cluster first, nothing is left to remove the
file system and it keeps billing until you delete it by hand in the FSx
console:

```bash
kubectl delete -f k8s/03-weights-pvc.yaml           # deletes the FSx file system AND the weights on it
aws fsx describe-file-systems --query 'FileSystems[].[FileSystemId,Lifecycle]' --output text   # wait until it is gone
eksctl delete cluster --name $CLUSTER               # cluster, nodes, network
aws ec2 delete-security-group --group-id $FSX_SECURITY_GROUP    # only if the cluster delete left the VPC
aws iam delete-role-policy --role-name inkling-weights-reader --policy-name read-weights   # Option A only
aws iam delete-role --role-name inkling-weights-reader                                    # Option A only
```

The S3 bucket and its contents are not touched by any of this.

---

## Changing things

- **Another context length or GPU count:** edit `MAX_MODEL_LEN` or the GPU
  numbers in a `06-*.yaml` file, keep `TENSOR_PARALLEL_SIZE` equal to the GPU
  count, and `kubectl apply -f` it again. The pod is replaced.
- **A flag for every case:** edit the command in `05-servingruntime.yaml`, make
  the same change in the recipes, apply the runtime, then delete the pod
  (`kubectl delete pod -n inkling -l serving.kserve.io/inferenceservice=$SERVICE`)
  so a new one starts with it.
- **After any edit**, run `python k8s/check_manifests.py`. It fails if the
  Kubernetes command and the recipes no longer match.
- **A new model revision:** change the revision in the recipes, the Job and the
  `storageUri` of each `06-*.yaml` (the check script catches a mismatch), run
  the Job again, then apply the InferenceService. The old revision's folder
  stays until you delete it.
- **Two servers on one node:** the TP4 cases use 4 of a node's 8 GPUs, so two
  different TP4 InferenceServices, or `maxReplicas: 2`, fit on one node.

## Troubleshooting

| What you see | Likely cause | What to do |
|---|---|---|
| PVC stays `Pending` | Wrong subnet or security group, or the driver lacks permission | `kubectl describe pvc inkling-weights -n inkling`, read the events; check step 3's role and step 4's values |
| Job pod stays `ContainerCreating` | The file system cannot be mounted: ports 988/1018-1023 blocked, or a different zone | `kubectl describe pod -n inkling -l job-name=load-weights`; recheck the security group rules |
| Pod events mention a missing `lustre` module or mount type | The node image has no Lustre client | The driver can install it: its Helm chart has `node.lustreClientInstaller.enabled`; see https://github.com/kubernetes-sigs/aws-fsx-csi-driver/blob/master/docs/install.md |
| Job log: `AccessDenied` (Option A) | The pod has no S3 permission | Check the pod identity association and the bucket name in the policy; delete the Job and apply again |
| Job: `sha256sum: WARNING ... did NOT match` | A file differs from the manifest | Run the Job again; if it repeats, the bucket copy is damaged: mirror it again to a new path |
| Server pod stays `Pending` | No GPU node, or no free GPUs | `kubectl describe pod -n inkling <pod>`; check `kubectl get nodes -l workload=inkling` and the node's `nvidia.com/gpu` |
| Node shows no `nvidia.com/gpu` | NVIDIA device plugin missing | `kubectl get pods -n kube-system \| grep nvidia`; install it: https://github.com/NVIDIA/k8s-device-plugin#quick-start |
| Server log: "weights ... have not passed their hash check" | The Job has not finished, or loaded a different revision | Finish step 6; the folder in `storageUri` must be the one the Job filled |
| Server log: CUDA or driver version error | The node's NVIDIA driver is too old for CUDA 13.2 | The EKS GPU image ships two driver versions (580 and 595) and picks one at first boot; see the EKS docs on choosing the driver, or use the GPU Operator to install a newer one |
| Pod restarts after exactly an hour | Loading took longer than the startup probe allows | Raise `failureThreshold` in `05-servingruntime.yaml`, or raise `perUnitStorageThroughput` for faster reads (new file system needed) |
| Pod killed, `OOMKilled` | Memory limit too low for loading | Raise `memory` in the `06-*.yaml` file |

Useful commands for looking around:

```bash
kubectl get all -n inkling                         # everything in the namespace
kubectl describe pod -n inkling <pod name>         # why a pod is not starting (events at the bottom)
kubectl logs -n inkling <pod name> -c kserve-container --previous   # log of the container's previous run
kubectl get events -n inkling --sort-by=.lastTimestamp | tail -20
```

## What is not yet confirmed

Nothing here has run on a real cluster. These are the points most likely to
need a change the first time:

- **`env` merging.** Each InferenceService sets `TENSOR_PARALLEL_SIZE` and
  `MAX_MODEL_LEN`, overriding the runtime's defaults. KServe's docs do not
  spell out how an InferenceService's `env` merges with the runtime's. Step 8's
  `command:` log line shows whether it did.
- **The Service name and port.** Step 9 assumes KServe names the Service
  `<name>-predictor` and maps port 80 to vLLM's 8000, which the docs do not
  state. `kubectl get svc -n inkling` shows the real one.
- **The NVIDIA driver.** Whether the EKS GPU image's driver supports CUDA 13.2
  (the nightly vLLM image) is not confirmed.
- **The Lustre client on the nodes.** Mounting needs the Lustre client in the
  node image. The driver's docs describe installing it as optional on Amazon
  Linux 2023; whether the EKS images already include it is not confirmed.
- **Lustre version `2.15`.** The driver's own docs list only 2.10 and 2.12; the
  EKS docs mention 2.15. If the file system fails to create, try `"2.12"`.
- **Capacity Block fields in `cluster.yaml`.** The commented lines follow
  eksctl's documented shape but were not validated.
- **KServe's install script.** It was not run; read it before running it.
- **Throughput and timing.** The 11-minute read estimate is arithmetic from the
  file system's rated throughput, not a measurement.
- **Fields on the runtime.** `startupProbe`, `volumes` and `volumeMounts` are
  ordinary pod fields that the ServingRuntime is expected to pass through.

Sources: [KServe docs 0.21](https://kserve.github.io/website/),
[Amazon EKS: FSx for Lustre CSI driver](https://docs.aws.amazon.com/eks/latest/userguide/fsx-csi.html),
[aws-fsx-csi-driver](https://github.com/kubernetes-sigs/aws-fsx-csi-driver),
[EKS-optimized accelerated AMIs](https://docs.aws.amazon.com/eks/latest/userguide/ml-eks-optimized-ami.html),
[EKS Capacity Blocks](https://docs.aws.amazon.com/eks/latest/userguide/capacity-blocks.html),
[EC2 P5](https://aws.amazon.com/ec2/instance-types/p5/) and
[P6](https://aws.amazon.com/ec2/instance-types/p6/) instances.

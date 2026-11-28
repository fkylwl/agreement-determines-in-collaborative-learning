# Task-Information Endpoint Confirmation Protocol

## Scientific question

Does task information used by an otherwise matched binary aggregation policy
improve final held-out accuracy, beyond the effects of candidate construction,
mean staleness attenuation, response-evaluation cost, and switching dynamics?

The experiment is a confirmatory follow-up. Earlier task-response results are
used only to motivate the design and approximate formal sample size. They are
not pooled with this holdout.

## Action and response

At round `t`, the server constructs two operator-consistent FedProx candidates
with staleness attenuation

\[
\vartheta\in\{0,0.5\},\qquad
p_i(\vartheta)=
\frac{p_i\exp(-\vartheta d_i)}
{\sum_jp_j\exp(-\vartheta d_j)}.
\]

Each local objective includes the FedProx penalty with the frozen strength
`fedprox_mu=0.01`; the value is recorded in every job summary and authenticated
with the configuration and execution code.

Every client holds a response partition disjoint from its local-training
partition. For candidate `vartheta`, client `i` evaluates four rotating
response examples and reports the mean and standard error of the per-example
loss reduction

\[
g_{i,t}(\vartheta)
=\overline\ell_{i,t}(0)-\overline\ell_{i,t}(\vartheta).
\]

With original client population size `N_i`, the task-response arm selects

\[
\vartheta_t=\arg\max_{\vartheta\in\{0,0.5\}}
\left\{
\sum_i\frac{N_i}{\sum_jN_j}g_{i,t}(\vartheta)
-\lambda(\vartheta-\vartheta_{t-1})^2
\right\},
\qquad \lambda=0.001.
\]

Thus larger response means larger cross-entropy reduction; the algorithm does
not maximize cross-entropy loss.

## Development stage

Eight development seeds run two arms:

1. `natural`: `vartheta=0` throughout;
2. `task_response`: the task-informed binary policy above.

Test outcomes are not recorded. The freeze script reads only action traces and
integrity fields from `task_response`. It freezes:

- `static_theta`: the development mean selected `vartheta`;
- `blind_p01`: the pooled transition probability from `0` to `0.5`;
- `blind_p10`: the pooled transition probability from `0.5` to `0`.

Validation accuracy and loss do not enter these quantities or the formal
release decision. Development authorizes formal execution when all jobs and
traces are complete, response partitions are disjoint from training, both
binary actions occur in every task-response run, and every run switches at
least four times.

## Formal arms

Forty new formal seeds run four matched arms:

1. `natural`: `vartheta=0` throughout;
2. `static_dose_matched`: the development-frozen `static_theta` throughout;
3. `task_blind_schedule`: evaluates the same candidates on the same response
   examples as `task_response`, but discards all response values and selects
   through a development-frozen two-state Markov process;
4. `task_response`: uses the population-weighted loss-reduction rule.

The task-blind and task-response arms share candidate sets, response examples,
candidate operator calls, scalar uploads, and model-payload accounting. Their
only policy difference is whether the response values determine the action.
The Markov schedule is generated from a frozen random seed and cannot read
training, validation, response, or test outcomes.

All arms share initialization, client partitions, client schedules, message
delays, local minibatch randomness, and operator semantics within seed.

## Primary endpoint and decision

The sole primary endpoint is the paired seed-level difference

\[
\Delta_{\rm primary}
=\operatorname{TestAcc}_{\rm task\ response}
-\operatorname{TestAcc}_{\rm task\ blind}.
\]

Task information is confirmed to improve the final endpoint only if all three
conditions hold:

1. the two-sided 95% paired t interval has lower bound above zero;
2. a two-sided paired sign-flip randomization test of the mean, using
   1,000,000 frozen-seed sign assignments, has `p <= 0.05`;
3. every leave-one-seed-out mean is positive.

The seed is the independent unit. Rounds are policy inputs, not replicates.
Final test loss, validation trajectory AUCs, Natural comparisons, static-dose
comparisons, action occupancy, and switching frequency are secondary.

The randomization seed and replicate count are frozen before the formal data
are read. Because exhaustive enumeration would require `2^40` assignments,
the result is reported as Monte Carlo randomization inference rather than as
an exact test.

## Cost accounting

The experiment separately records:

- candidate-example evaluations;
- response scalar-upload bits;
- candidate operator calls;
- dense FP32 candidate-model payload bytes under an explicit reference
  dissemination model;
- local-training, candidate-construction, response-evaluation, evaluation, and
  total wall-clock times with device synchronization.

The candidate-example ratio is not described as total compute or total
communication overhead.

## Interpretation boundary

A positive result supports a causal endpoint claim for the declared TinyVGG,
FedProx, non-IID, delayed collaborative-learning system. It does not establish
architecture, optimizer, dataset, or deployment universality.

## Execution order

The confirmation chain is run in three authenticated steps. Development must
finish and pass the action-only audit before the formal configuration exists.

```bash
python3 \
  high_accuracy_compute_matched/scripts/run_fedprox_task_information_endpoint.py \
  --config high_accuracy_compute_matched/configs/cifar10_fedprox_task_information_endpoint_development.yaml \
  --out high_accuracy_compute_matched/results/cifar10_fedprox_task_information_endpoint_development \
  --device cuda:0 --workers 2 --clean-output

python3 \
  high_accuracy_compute_matched/scripts/analyze_fedprox_task_information_endpoint.py \
  --result high_accuracy_compute_matched/results/cifar10_fedprox_task_information_endpoint_development \
  --out high_accuracy_compute_matched/results/cifar10_fedprox_task_information_endpoint_development/analysis

python3 \
  high_accuracy_compute_matched/scripts/freeze_fedprox_task_information_endpoint.py \
  --development-result high_accuracy_compute_matched/results/cifar10_fedprox_task_information_endpoint_development \
  --template high_accuracy_compute_matched/configs/cifar10_fedprox_task_information_endpoint_fedavg_seed_matched_holdout_template.yaml \
  --out-config high_accuracy_compute_matched/configs/cifar10_fedprox_task_information_endpoint_fedavg_seed_matched_holdout_frozen.yaml \
  --out-manifest high_accuracy_compute_matched/results/cifar10_fedprox_task_information_endpoint_fedavg_seed_matched_selection/frozen_manifest.json
```

The 160 formal jobs then use only the frozen configuration and authenticated
code:

```bash
python3 \
  high_accuracy_compute_matched/scripts/run_fedprox_task_information_endpoint.py \
  --config high_accuracy_compute_matched/configs/cifar10_fedprox_task_information_endpoint_fedavg_seed_matched_holdout_frozen.yaml \
  --out high_accuracy_compute_matched/results/cifar10_fedprox_task_information_endpoint_fedavg_seed_matched_formal \
  --frozen-manifest high_accuracy_compute_matched/results/cifar10_fedprox_task_information_endpoint_fedavg_seed_matched_selection/frozen_manifest.json \
  --device cuda:0 --workers 2 --clean-output

python3 \
  high_accuracy_compute_matched/scripts/analyze_fedprox_task_information_endpoint.py \
  --result high_accuracy_compute_matched/results/cifar10_fedprox_task_information_endpoint_fedavg_seed_matched_formal \
  --out high_accuracy_compute_matched/results/cifar10_fedprox_task_information_endpoint_fedavg_seed_matched_formal/analysis
```

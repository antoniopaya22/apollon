# Security policy

Apollon is research software for intrusion detection. If you find a vulnerability in the
code (for example, unsafe handling of input files), please report it privately through
[GitHub's private vulnerability reporting](https://github.com/antoniopaya22/apollon/security/advisories/new)
rather than in a public issue.

Model files saved with `save_model` use joblib (pickle). Only load model files from
sources you trust.

## The pinned environment of the paper

`research/requirements.txt` keeps the versions used for the paper, on purpose, so that its
results can be reproduced. Several of them have known vulnerabilities, some critical: old
releases of PyTorch and Keras can run code when they load an untrusted model file. We do not
update that file, and we dismiss its Dependabot alerts.

If you install it, use a separate virtual environment or a container, and load only data and
model files that you created or trust. The `apollon-ids` package does not depend on that file.

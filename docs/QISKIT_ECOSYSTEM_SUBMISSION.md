# Qiskit Ecosystem Submission Playbook (`qiskit-qlink`)

This checklist maps `qiskit-qlink` against the official automated checkups in
[`Qiskit/ecosystem`](https://github.com/Qiskit/ecosystem) (`resources/checks.toml`
and `.github/ISSUE_TEMPLATE/01_submission.yml`).

---

## 1. Pre-Submission Steps (Before Opening the Ecosystem Issue)

1. **Create the public GitHub repository** `https://github.com/JaviCKP/qiskit-qlink`
   and push this standalone repository to `main`:
   ```bash
   git remote add origin https://github.com/JaviCKP/qiskit-qlink.git
   git push -u origin main
   ```
2. **Set GitHub Repository Metadata** (satisfies checkups `[G14]` and `[G15]`):
   - **About / Description:** `Discrete-event photonic quantum link and entanglement simulator with Qiskit 2.x BackendV2, BaseSamplerV2, and transpiler plugins.`
   - **Website:** `https://javickp.github.io/qiskit-qlink/`
   - **Topics:** `qiskit`, `quantum-networking`, `quantum-optics`, `photonics`, `entanglement`, `quantum-simulation`
3. **Enable GitHub Pages** (`Settings -> Pages -> Source: GitHub Actions`) so
   `.github/workflows/docs.yml` publishes `https://javickp.github.io/qiskit-qlink/`
   (satisfies `[012]`, `[013]`, `[025]`, `[026]`).
4. **Publish `v0.1.0` to PyPI** (recommended; satisfies `[P00]`, `[P12]`, `[P13]`,
   `[Q02]`, `[Q03]`, `[Q04]`):
   - Register PyPI Trusted Publisher for `JaviCKP/qiskit-qlink` -> workflow
     `release-pypi.yml` -> environment `pypi`.
   - Tag and publish GitHub release `v0.1.0` (`git tag v0.1.0 && git push origin v0.1.0`).
5. **Confirm CI & compliance checks are green:**
   - GitHub Actions `CI` workflow green across Python 3.12–3.14 & wheel smoke test.
   - `qiskit-qlink validate` passes all 4 experimental benchmarks.
   - `qiskit-qlink ecosystem-check` passes all Qiskit 2.x plugin checks.

---

## 2. Exact Values for `Qiskit/ecosystem` Submission Form

Open [https://qisk.it/add-to-ecosystem](https://qisk.it/add-to-ecosystem) and paste:

- **Project name:** `qiskit-qlink`
- **Description (129 chars, strictly <= 135 chars for `[014]`):**
  `Discrete-event photonic quantum link and entanglement simulator with Qiskit 2.x BackendV2, BaseSamplerV2, and transpiler plugins.`
- **Contact email:** *(your institutional `@uma.es` or GitHub email)*
- **Category:** `Circuit simulator`
- **Labels (5 max):**
  - `physics`
  - `provider`
  - `quantum information`
  - `research`
  - `openqasm`
- **Interface/API:**
  - `Python`
  - `Command-line interface (CLI)`
- **Stability and support expectations (`maturity`):** `experimental` *(matches `Development Status :: 4 - Beta` for `[P11]`; upgrade to `production-ready` + `5 - Production/Stable` at `v1.0.0`)*
- **GitHub repository (`source_url`):** `https://github.com/JaviCKP/qiskit-qlink`
- **Home page (`home_url`):** *(leave empty to satisfy `[011]` and `[027]` — do not repeat the GitHub or docs URL)*
- **Documentation (`docs_url`):** `https://javickp.github.io/qiskit-qlink/` *(only fill after GitHub Pages is live and returns HTTP 200 for `[012]`/`[016]`!)*
- **Packages (`package_urls`):**
  ```text
  https://pypi.org/project/qiskit-qlink
  https://github.com/JaviCKP/qiskit-qlink/blob/main/pyproject.toml
  ```
  *(Remove the `pypi.org` line if submitting before the first PyPI release so `[016]` does not hit a 404!)*
- **Reference paper (`paper_url`):** *(add arXiv / DOI URL once the preprint is posted)*
- **Code of Conduct:** `[x] I agree to follow the Qiskit Code of Conduct`

---

## 3. Compliance Matrix Against `Qiskit/ecosystem` Checkups

| Check ID | Importance | Requirement | Status in `qiskit-qlink` |
| :--- | :--- | :--- | :--- |
| `[000]` | CRITICAL | Meaningful Qiskit integration | `PhotonicLinkBackend(BackendV2)`, `PhotonicLinkSamplerV2(BaseSamplerV2)`, `qiskit.transpiler.init` plugin, grouped Aer `SamplerV2` & Kraus `DensityMatrix` engine |
| `[001]` / `[G09]` / `[G10]` / `[S00]` | CRITICAL / IMPORTANT | OSI-approved license | Canonical `Apache-2.0` `LICENSE` + `license = "Apache-2.0"` in `pyproject.toml` |
| `[COC]` | CRITICAL | Adhere to Qiskit Code of Conduct | `CODE_OF_CONDUCT.md` explicitly adopting `https://qisk.it/coc` |
| `[Q20]` / `[Q02]` | CRITICAL / IMPORTANT | Compatible with Qiskit SDK `>=2.0` | Tested on Qiskit 2.5.1; `qiskit>=2.0,<3.0` |
| `[Q03]` / `[Q04]` | RECOMMENDATION | Major version cap, no pre-releases | `qiskit>=2.0,<3.0` and `qiskit-aer>=0.17,<1.0` |
| `[020]` | CRITICAL | V2 Primitives compatibility | Native `PhotonicLinkSamplerV2(BaseSamplerV2)` + `BackendSamplerV2` interop |
| `[014]` | IMPORTANT | Description <= 135 characters | 129 characters |
| `[P11]` | STRONG-REC | Classifier matches maturity | `Development Status :: 4 - Beta` paired with `experimental` |
| `[G12]` / `[G07]` | IMPORTANT / STRONG-REC | Ongoing commit activity | Maintain commits within every 2 months during the first year |
| `[G14]` / `[G15]` | NICE-TO-HAVE | GitHub `qiskit` topic & About line | Documented in Step 1 above |

> **Note on `Very Early Project` status:** In `Qiskit/ecosystem`, repositories less
> than 3 months old are accepted into `members/` immediately with status
> `Very Early Project` and automatically graduate to `Early Project` (appearing on
> `www.ibm.com/quantum/ecosystem`) once the repository reaches 3 months of age with
> recent commit activity (`[G12]`). Once merged, add the official Qiskit Ecosystem
> badge from `https://qisk.it/ecosystem-badges` to `README.md`.

# jasp-factor

Number of Factors, PCA, EFA, CFA, and Latent Class Analysis module for NEO JASP (Python SDK + jasp-graphs).

Built on [`RensDofferhoff/jasp-sdk`](https://github.com/RensDofferhoff/jasp-sdk) + [`RensDofferhoff/jasp-graphs`](https://github.com/RensDofferhoff/jasp-graphs).

## Analyses Included
- `numberOfFactors`
- `principalComponentAnalysis`
- `exploratoryFactorAnalysis`
- `confirmatoryFactorAnalysis`
- `latentClassAnalysis`

## Installation & Testing

```bash
uv pip install git+https://github.com/RensDofferhoff/jasp-sdk.git
uv pip install git+https://github.com/RensDofferhoff/jasp-graphs.git
uv pip install git+https://github.com/RensDofferhoff/jasp-factor.git

# Run module test suite
pytest tests
```

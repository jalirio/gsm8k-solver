# GSM8K Solver
### Grade School Math Word Problems

gsm8k_original.py reproduces the behaviour of the original gsm8k.py implementation, but explicitly implements the Solver and Scorer methods.
This makes it easier to modify or experiment with these components.  
gsm8k_custom_solver.py implements a solver that breaks problem resolution into smaller, sequential steps.

Small models perform surprisingly well on GSM8K, which motivated my attempt to decompose problem-solving into smaller steps.  
Initial results were disappointing. Further investigation suggested that the models' good performance was due to the examples provided alongside the benchmark problems.  
Adding examples to the first step of the custom solver significantly improved its execution quality.
The remaining steps are not implemented to achieve rseliable execution, they are included to illustrate the intended solver architecture.

Framework: Inspect AI  
Benchmark: GSM8K


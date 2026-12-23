# GSM8K Solver
### Grade School Math Word Problems

gsm8k_custom_solver.py implements a solver that breaks problem resolution into smaller, sequential steps.  
gsm8k_critique_solver.py implements the self-critique() method and extends the scorer to evaluate both the initial answer and the answer after critique, also reporting correction and regression rates.  
gsm8k_original.py reproduces the behaviour of the original gsm8k.py implementation, but explicitly implements the Solver and Scorer methods.
This makes it easier to modify or experiment with these components.

Small models perform surprisingly well on GSM8K, which motivated my attempt to decompose problem-solving into smaller steps.  
Initial results were disappointing. Further investigation suggested that the models' good performance was due to the examples provided alongside the benchmark problems.  
Adding examples to the first step of the custom solver significantly improved its execution quality.
The remaining steps are not implemented to achieve reliable execution, they are included to illustrate the intended solver architecture.

The self_critique() implementation was intended to explore Inspect AI's self-critique functionality and results visualisation.
Functionality and results presentation successfully verified.
Future work is to run the implementation and investigate whether self-critique improves, degrades or leaves the initial results unchanged.

Framework: Inspect AI  
Benchmark: GSM8K


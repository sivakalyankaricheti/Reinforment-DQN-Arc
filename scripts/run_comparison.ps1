param(
    [string]$DataDir = 'D:\DQNProjectData',
    [int]$Episodes = 5000,
    [int[]]$Seeds = @(42, 43, 44),
    [int]$EvalSamples = 256
)

$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $DataDir)) {
    throw "Dataset directory not found: $DataDir"
}

$classifier = 'models/classifier.pt'
if (-not (Test-Path -LiteralPath $classifier)) {
    python -m src.train_classifier --data-dir $DataDir --output $classifier
    if ($LASTEXITCODE -ne 0) { throw 'Classifier training failed' }
}

$variants = @(
    @{ Name = 'dqn'; Architecture = 'dqn'; Double = $false },
    @{ Name = 'dueling'; Architecture = 'dueling'; Double = $false },
    @{ Name = 'double-dueling'; Architecture = 'dueling'; Double = $true }
)
$resultArgs = @()
foreach ($variant in $variants) {
    foreach ($seed in $Seeds) {
        $runDir = "runs/$($variant.Name)-seed$seed"
        $trainArgs = @('-m', 'src.train_dqn', '--data-dir', $DataDir, '--classifier', $classifier,
                       '--architecture', $variant.Architecture, '--episodes', "$Episodes", '--seed', "$seed",
                       '--eval-samples', "$EvalSamples", '--output-dir', $runDir)
        if ($variant.Double) { $trainArgs += '--double' }
        python @trainArgs
        if ($LASTEXITCODE -ne 0) { throw "Training failed: $($variant.Name), seed $seed" }

        $agent = Join-Path $runDir 'best.pt'
        $metrics = Join-Path $runDir 'test_metrics.json'
        python -m src.evaluate --data-dir $DataDir --classifier $classifier --agent $agent --output $metrics
        if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $($variant.Name), seed $seed" }
        $resultArgs += @('--result', "$($variant.Name)=$metrics")
    }
}
python -m src.compare_results @resultArgs --output runs/comparison.md
if ($LASTEXITCODE -ne 0) { throw 'Comparison aggregation failed' }

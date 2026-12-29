#requires -Version 7.0
param(
    [string]$Question = '请用计算器计算 (125+75)×38。',
    [string]$ServerPath,
    [string]$ModelPath,
    [switch]$Check,
    [switch]$Web,
    [string]$Session,
    [string]$NewSession,
    [string]$TurnId,
    [string]$Database,
    [ValidateRange(1,2147483647)][int]$ContextBudget = 8000,
    [switch]$Interactive
)
$ErrorActionPreference = 'Stop'
if ($Web -and ($Check -or $Session -or $NewSession -or $Interactive -or $TurnId -or $PSBoundParameters.ContainsKey('Question'))) {
    throw '网页模式请通过浏览器选择会话并发送消息。'
}
if ($TurnId -and ($Check -or $Interactive -or -not ($Session -or $NewSession))) {
    throw '请为单次请求指定会话和 TurnId。'
}
if ($Session -and $NewSession) { throw '请选择已有会话或新建会话。' }
if ($Check -and ($Session -or $NewSession -or $Interactive -or $Database -or $PSBoundParameters.ContainsKey('ContextBudget'))) {
    throw '自动测试使用隔离数据库，请单独指定 -Check。'
}
$localPaths = Join-Path $PSScriptRoot 'local-paths.json'
if (Test-Path -LiteralPath $localPaths) {
    $config = Get-Content -LiteralPath $localPaths -Raw -Encoding utf8 | ConvertFrom-Json
    if (-not $ServerPath) { $ServerPath = $config.server }
    if (-not $ModelPath) { $ModelPath = $config.model }
}
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw '请先在项目目录执行 uv sync --locked。' }
if (-not $ServerPath -or -not $ModelPath) { throw '请传入 -ServerPath 和 -ModelPath。' }
$server = (Resolve-Path -LiteralPath $ServerPath).Path
$modelFile = (Resolve-Path -LiteralPath $ModelPath).Path
$port = 18463
if ($port -in [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port) {
    throw "端口 $port 已被占用。请使用空闲端口或直接运行命令行客户端。"
}
$base = "http://127.0.0.1:$port"
$aliasName = 'qwen2.5-1.5b-instruct'
$serverArgs = @('--offline','-m',('"' + $modelFile + '"'),'--alias',$aliasName,
    '--host','127.0.0.1','--port',$port,'--no-webui','--jinja','-c','8192',
    '-np','1','-t','4','--seed','42')
$process = Start-Process -FilePath $server -ArgumentList $serverArgs -WindowStyle Hidden -PassThru
try {
    $ready = $false
    $timer = [Diagnostics.Stopwatch]::StartNew()
    while ($timer.Elapsed.TotalSeconds -lt 40) {
        if ($process.HasExited) { throw "模型服务启动失败，退出码 $($process.ExitCode)。" }
        try {
            $response = Invoke-RestMethod -Uri "$base/health" -NoProxy -TimeoutSec 2
            if ($response.status -eq 'ok') { $ready = $true; break }
        } catch [System.Net.Http.HttpRequestException], [Microsoft.PowerShell.Commands.HttpResponseException], [System.Threading.Tasks.TaskCanceledException] {
            # Loading the model may temporarily refuse connections or return HTTP 503.
            $lastError = $_.Exception.Message
        }
        Start-Sleep -Milliseconds 250
    }
    if (-not $ready -or $process.HasExited) { throw "模型服务未就绪。$lastError" }
    $child = [Diagnostics.ProcessStartInfo]::new($python)
    $child.UseShellExecute = $false
    $child.WorkingDirectory = $PSScriptRoot
    $child.Environment['LLM_BASE_URL'] = "$base/v1"
    $child.Environment['LLM_MODEL'] = $aliasName
    $child.Environment['PYTHONUTF8'] = '1'
    if ($Web) {
        $cliArgs = @('-m','app.web','--context-budget', $ContextBudget.ToString())
        if ($Database) { $cliArgs += @('--db', [IO.Path]::GetFullPath($Database)) }
    } elseif ($Check) {
        $cliArgs = @('-m','pytest','-q','tests/local_model.py','tests/local_sessions.py',
                     'tests/local_memory.py','tests/local_reliability.py','tests/local_web.py')
    } else {
        $cliArgs = @('-m','app','--trace','--context-budget', $ContextBudget.ToString())
        if ($Session) { $cliArgs += @('--session', $Session) }
        if ($NewSession) { $cliArgs += @('--new', $NewSession) }
        if ($TurnId) { $cliArgs += @('--turn-id', $TurnId) }
        if ($Database) { $cliArgs += @('--db', [IO.Path]::GetFullPath($Database)) }
        if ($Interactive) { $cliArgs += '--interactive' }
        else { $cliArgs += @('--',$Question) }
    }
    foreach ($item in @('-X','utf8') + $cliArgs) { $child.ArgumentList.Add($item) }
    $client = [Diagnostics.Process]::Start($child)
    $client.WaitForExit()
    $status = $client.ExitCode
} finally {
    if (-not $process.HasExited) {
        Stop-Process -InputObject $process
        $process.WaitForExit()
    }
}
exit $status

# Install Ray natively on Windows with uv (PowerShell 5.1+ / 7+).
#
# One-command fresh-machine install:
#   irm https://github.com/22-ai-00/ray/releases/latest/download/install.ps1 | iex
#
# Parameterized invocation (pinned version, upgrade preserving ~/.ray-fh, or skip setup):
#   & ([scriptblock]::Create((irm https://github.com/22-ai-00/ray/releases/latest/download/install.ps1))) -Version v0.2.6 -Upgrade -NoSetup
#
# Local checkout:
#   .\install.ps1                 # installs all channel extras ([all]: lark-channel-sdk + lark-oapi + segno + websockets)
#   .\install.ps1 -Feishu         # Feishu WS + QR setup only ([feishu])
#   .\install.ps1 -NoChannels     # core + Telegram + Email only (pure stdlib)
#   .\install.ps1 -Editable       # editable install for local development
#
# Environment overrides: FREEHAND_INSTALL_SPEC, RAY_VERSION, RAY_REF, RAY_GITHUB_REPO,
# FREEHAND_UPDATE_REPO, RAY_LANG, FREEHAND_LANG.
[CmdletBinding()]
param(
    [switch]$All,
    [switch]$Feishu,
    [switch]$NoChannels,
    [switch]$NoFeishu,
    [switch]$Editable,
    [switch]$GitHub,
    [string]$Version = "",
    [string]$Ref = "",
    [switch]$Upgrade,
    [switch]$Setup,
    [switch]$NoSetup,
    [switch]$NoAutoUv,
    [string]$FromBackup = "",
    [switch]$DryRun,
    [Alias('h')][switch]$Help
)

& {
    $ErrorActionPreference = 'Stop'

    # Keep pure 7-bit ASCII without a BOM so `irm ... | iex` and local runs work in PS 5.1+ / 7+.
    function Format-RayText {
        param(
            [string]$Template,
            [object[]]$Values = @()
        )
        $decoded = [regex]::Replace($Template, '\\u([0-9A-Fa-f]{4})', {
            param($m)
            [char][Convert]::ToInt32($m.Groups[1].Value, 16)
        })
        if ($Values.Count -gt 0) {
            return ($decoded -f $Values)
        }
        return $decoded
    }

    # Ensure TLS 1.2 on Windows PowerShell 5.1 before any HTTPS downloads.
    try {
        [Net.ServicePointManager]::SecurityProtocol = (
            [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
        )
    } catch {
    }

    $RepoSlug = $env:RAY_GITHUB_REPO
    if ([string]::IsNullOrWhiteSpace($RepoSlug)) {
        $RepoSlug = $env:FREEHAND_UPDATE_REPO
    }
    if ([string]::IsNullOrWhiteSpace($RepoSlug)) {
        $RepoSlug = '22-ai-00/ray'
    }
    $RepoSlug = $RepoSlug.Trim().Trim('/')
    $GitHubBase = $env:RAY_GITHUB_BASE_URL
    if ([string]::IsNullOrWhiteSpace($GitHubBase)) {
        $GitHubBase = 'https://github.com'
    }
    $GitHubBase = $GitHubBase.Trim().TrimEnd('/')
    $ApiBase = $env:RAY_GITHUB_API_BASE
    if ([string]::IsNullOrWhiteSpace($ApiBase)) {
        $ApiBase = 'https://api.github.com'
    }
    $ApiBase = $ApiBase.Trim().TrimEnd('/')
    $RepoUrl = "git+${GitHubBase}/${RepoSlug}.git"
    $DistName = 'freehand-ai'
    $WheelPrefix = 'freehand_ai'
    $PythonSpec = '>=3.11'

    function Resolve-RayLangOverride {
        param([string]$Raw)
        if ([string]::IsNullOrWhiteSpace($Raw)) { return '' }
        $norm = $Raw.Trim().ToLowerInvariant()
        if ($norm -in @('auto', 'system', 'default')) { return 'auto' }
        if ($norm.StartsWith('zh') -or $norm -in @('chinese', 'cn')) { return 'zh' }
        if ($norm.StartsWith('en') -or $norm -in @('english')) { return 'en' }
        return ''
    }

    function Resolve-RayLang {
        $ov = Resolve-RayLangOverride $env:RAY_LANG
        if ($ov -eq 'zh' -or $ov -eq 'en') { return $ov }
        if ([string]::IsNullOrWhiteSpace($env:RAY_LANG)) {
            $fhOv = Resolve-RayLangOverride $env:FREEHAND_LANG
            if ($fhOv -eq 'zh' -or $fhOv -eq 'en') { return $fhOv }
        }
        try {
            $uiName = [System.Globalization.CultureInfo]::CurrentUICulture.Name
            if (-not [string]::IsNullOrWhiteSpace($uiName) -and $uiName.ToLowerInvariant().StartsWith('en')) {
                return 'en'
            }
        } catch {
        }
        return 'zh'
    }

    $RayLang = Resolve-RayLang
    $IsZh = ($RayLang -eq 'zh')

    function Show-Usage {
        if ($IsZh) {
            Write-Host (Format-RayText '\u7528\u6cd5\uff1ainstall.ps1 [\u9009\u9879]')
            Write-Host ''
            Write-Host (Format-RayText '\u9009\u9879\uff1a')
            Write-Host (Format-RayText (
                    '  -All                 \u5b89\u88c5\u5168\u90e8\u6d88\u606f\u901a\u9053\u4f9d\u8d56\uff08lark-cha' +
                    'nnel-sdk + lark-oapi + segno + websockets\uff09[\u9ed8\u8ba4]'
                ))
            Write-Host (Format-RayText (
                    '  -Feishu              \u4ec5\u5b89\u88c5\u98de\u4e66\u4e0e\u626b\u7801\u4f9d\u8d56\uff08lark-cha' +
                    'nnel-sdk + lark-oapi + segno\uff09'
                ))
            Write-Host (Format-RayText (
                    '  -NoChannels          \u8df3\u8fc7\u53ef\u9009\u901a\u9053\u4f9d\u8d56\uff08Telegram \u4e0e Emai' +
                    'l \u4fdd\u6301\u7eaf\u6807\u51c6\u5e93\uff09'
                ))
            Write-Host (Format-RayText '  -NoFeishu            -NoChannels \u7684\u522b\u540d')
            Write-Host (Format-RayText (
                    '  -Editable            \u4ee5\u53ef\u7f16\u8f91\u6a21\u5f0f\u5b89\u88c5\u672c\u5730\u6e90\u7801' +
                    '\u76ee\u5f55'
                ))
            Write-Host (Format-RayText (
                    '  -GitHub              \u4ece GitHub Release \u4e0b\u8f7d\u6821\u9a8c\u540e\u7684 wheel ' +
                    '\u5b89\u88c5\uff08\u65e0\u9700 git\uff09'
                ))
            Write-Host (Format-RayText (
                    '  -Version <vX.Y.Z>    \u5b89\u88c5\u6307\u5b9a\u53d1\u5e03\u6807\u7b7e\uff08\u4e5f\u53ef\u901a' +
                    '\u8fc7 $env:RAY_VERSION \u6307\u5b9a\uff09'
                ))
            Write-Host (Format-RayText (
                    '  -Ref <ref>           \u4ece\u6307\u5b9a Git \u5206\u652f\u6216\u63d0\u4ea4\u5b89\u88c5' +
                    '\uff08\u9700\u8981 git\uff0c\u4e5f\u53ef\u8bbe\u7f6e $env:RAY_REF\uff09'
                ))
            Write-Host (Format-RayText (
                    '  -Upgrade             \u5e73\u6ed1\u5347\u7ea7\u5df2\u6709 uv tool \u5b89\u88c5\uff08\u4fdd' +
                    '\u7559 ~/.ray-fh\uff09'
                ))
            Write-Host (Format-RayText (
                    '  -Setup               \u5b89\u88c5\u5b8c\u6210\u540e\u81ea\u52a8\u8fd0' +
                    '\u884c ray setup'
                ))
            Write-Host (Format-RayText (
                    '  -NoSetup             \u8df3\u8fc7\u5b89\u88c5\u540e\u7684 ray setup ' +
                    '\u5f15\u5bfc\u63d0\u793a'
                ))
            Write-Host (Format-RayText (
                    '  -NoAutoUv            \u7f3a\u5c11 uv \u65f6\u76f4\u63a5\u62a5\u9519\uff0c\u4e0d\u81ea\u52a8' +
                    '\u5b89\u88c5 uv'
                ))
            Write-Host (Format-RayText (
                    '  -FromBackup <path>   \u5b89\u88c5\u540e\u4ece\u5907\u4efd\u5f52\u6863\u6062\u590d\u5e76\u8fd0' +
                    '\u884c ray setup --from-backup'
                ))
            Write-Host (Format-RayText (
                    '  -DryRun              \u4ec5\u6253\u5370\u89e3\u6790\u540e\u7684\u5b89\u88c5\u6b65\u9aa4\u5e76' +
                    '\u9000\u51fa'
                ))
            Write-Host (Format-RayText '  -Help, -h            \u663e\u793a\u6b64\u5e2e\u52a9\u4fe1\u606f')
        } else {
            Write-Host 'Usage: install.ps1 [options]'
            Write-Host ''
            Write-Host 'Options:'
            Write-Host '  -All                 Include all channel extras (lark-channel-sdk + lark-oapi + segno + websockets) [default]'
            Write-Host '  -Feishu              Include Feishu + QR extras only (lark-channel-sdk + lark-oapi + segno)'
            Write-Host '  -NoChannels          Skip optional channel extras (Telegram + Email remain stdlib)'
            Write-Host '  -NoFeishu            Alias for -NoChannels'
            Write-Host '  -Editable            Install a local checkout in editable mode'
            Write-Host '  -GitHub              Install verified release wheel from GitHub (no git required)'
            Write-Host '  -Version <vX.Y.Z>    Install a specific release tag (or set $env:RAY_VERSION)'
            Write-Host '  -Ref <ref>           Install from a Git branch or commit ref (requires git; or set $env:RAY_REF)'
            Write-Host '  -Upgrade             Upgrade an existing uv tool install cleanly without touching ~/.ray-fh'
            Write-Host '  -Setup               Run ray setup automatically after install'
            Write-Host '  -NoSetup             Skip the post-install ray setup prompt/handoff'
            Write-Host '  -NoAutoUv            Fail instead of auto-installing uv when uv is missing'
            Write-Host '  -FromBackup <path>   Run ray setup --from-backup <path> after install'
            Write-Host '  -DryRun              Print the resolved install steps and exit'
            Write-Host '  -Help, -h            Show this help message'
        }
    }

    function Test-RayRepoSlug {
        param([string]$Slug)
        if ([string]::IsNullOrWhiteSpace($Slug) -or $Slug -notmatch '^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$') {
            throw "error: invalid GitHub repository slug: ${Slug} (expected owner/repo)."
        }
        $parts = $Slug.Split('/')
        if ($parts[0] -in @('', '.', '..') -or $parts[1] -in @('', '.', '..')) {
            throw "error: invalid GitHub repository slug: ${Slug} (expected owner/repo)."
        }
    }

    function Normalize-RayTag {
        param([string]$Raw)
        $trimmed = $Raw.Trim()
        if ([string]::IsNullOrWhiteSpace($trimmed) -or
            $trimmed.Contains('..') -or
            $trimmed -match '[^A-Za-z0-9._+-]') {
            if ($IsZh) {
                throw (Format-RayText '\u9519\u8bef\uff1a\u65e0\u6548\u7684\u7248\u672c\u6807\u7b7e\uff1a{0}' @($Raw))
            }
            throw "error: invalid version tag: ${Raw}"
        }
        if ($trimmed -match '^[vV][0-9]') { return ('v' + $trimmed.Substring(1)) }
        if ($trimmed -match '^[0-9]') { return "v${trimmed}" }
        if ($IsZh) {
            throw (Format-RayText '\u9519\u8bef\uff1a\u65e0\u6548\u7684\u7248\u672c\u6807\u7b7e\uff1a{0}' @($Raw))
        }
        throw "error: invalid version tag: ${Raw}"
    }

    function Convert-TagToVersion {
        param([string]$Tag)
        if ($Tag -match '^[vV][0-9]') { return $Tag.Substring(1) }
        return $Tag
    }

    function Format-RayProxyHint {
        param(
            [string]$Action,
            [string]$Detail
        )
        $clean = [regex]::Replace([string]$Detail, '://[^/\s@]+@', '://***@').Trim()
        if ([string]::IsNullOrWhiteSpace($clean)) { $clean = 'network error' }
        return (
            "${Action}: ${clean}. Check your network connection and proxy settings " +
            "(HTTP_PROXY, HTTPS_PROXY, ALL_PROXY, NO_PROXY)."
        )
    }

    function Get-RayHttpStatusCode {
        param($ExceptionObj)
        try {
            if ($null -ne $ExceptionObj -and $null -ne $ExceptionObj.Response) {
                return [int]$ExceptionObj.Response.StatusCode
            }
        } catch {
        }
        return $null
    }

    function Extract-RayTagFromLocation {
        param([string]$Location)
        if ([string]::IsNullOrWhiteSpace($Location)) { return '' }
        $clean = $Location.Split('?')[0].Split('#')[0].TrimEnd('/')
        if ($clean -match '/tag/([^/]+)$') {
            $cand = [System.Uri]::UnescapeDataString($Matches[1])
            if (-not [string]::IsNullOrWhiteSpace($cand)) {
                return (Normalize-RayTag $cand)
            }
        }
        return ''
    }

    function Resolve-RayLatestTag {
        param(
            [string]$Repo,
            [string]$GhBase,
            [string]$ApBase
        )
        $latestUrl = "${GhBase}/${Repo}/releases/latest"
        $redirErr = ''
        try {
            $req = [System.Net.HttpWebRequest]::Create($latestUrl)
            $req.Method = 'GET'
            $req.AllowAutoRedirect = $false
            $req.Timeout = 20000
            $req.UserAgent = 'ray-installer'
            $resp = $null
            try {
                $resp = $req.GetResponse()
            } catch [System.Net.WebException] {
                $resp = $_.Exception.Response
                if ($null -eq $resp) { throw }
            }
            try {
                $status = [int]$resp.StatusCode
                if ($status -in @(301, 302, 303, 307, 308)) {
                    $loc = [string]$resp.Headers['Location']
                    $tag = Extract-RayTagFromLocation $loc
                    if (-not [string]::IsNullOrWhiteSpace($tag)) {
                        return $tag
                    }
                    $redirErr = "redirect location did not end with /tag/<tag>: ${loc}"
                } else {
                    $redirErr = "unexpected HTTP ${status} from ${latestUrl}"
                }
            } finally {
                if ($null -ne $resp) { $resp.Close() }
            }
        } catch {
            $redirErr = [string]$_.Exception.Message
        }

        $apiUrl = "${ApBase}/repos/${Repo}/releases/latest"
        try {
            $headers = @{
                'Accept' = 'application/vnd.github+json'
                'User-Agent' = 'ray-installer'
            }
            $data = Invoke-RestMethod -Uri $apiUrl -Headers $headers -TimeoutSec 20 -ErrorAction Stop
            $rawTag = [string]$data.tag_name
            if ([string]::IsNullOrWhiteSpace($rawTag)) {
                throw "API response missing tag_name"
            }
            return (Normalize-RayTag $rawTag)
        } catch {
            $detail = [string]$_.Exception.Message
            if (-not [string]::IsNullOrWhiteSpace($redirErr)) {
                $detail = "${detail} (redirect check failed: ${redirErr})"
            }
            throw (Format-RayProxyHint "error: failed to resolve latest release for ${Repo}" $detail)
        }
    }

    function Invoke-RayDownload {
        param(
            [string]$Url,
            [string]$DestPath,
            [int]$TimeoutSec = 180
        )
        $iwrParams = @{
            Uri = $Url
            OutFile = $DestPath
            TimeoutSec = $TimeoutSec
            Headers = @{ 'User-Agent' = 'ray-installer' }
            ErrorAction = 'Stop'
        }
        if ($PSVersionTable.PSVersion.Major -lt 6) {
            $iwrParams['UseBasicParsing'] = $true
        }
        try {
            Invoke-WebRequest @iwrParams | Out-Null
            return 200
        } catch {
            $status = Get-RayHttpStatusCode $_.Exception
            if ($status -eq 404) {
                return 404
            }
            $detail = [string]$_.Exception.Message
            if ($null -ne $status) {
                $detail = "HTTP ${status} from ${Url} (${detail})"
            }
            throw (Format-RayProxyHint "error: failed to download ${Url}" $detail)
        }
    }

    function Get-RayExpectedSha256 {
        param(
            [string]$SumsPath,
            [string]$Filename
        )
        $found = ''
        $lines = Get-Content -LiteralPath $SumsPath -Encoding UTF8 -ErrorAction Stop
        foreach ($rawLine in $lines) {
            $line = [string]$rawLine
            $line = $line.Trim()
            if ([string]::IsNullOrWhiteSpace($line) -or $line.StartsWith('#')) { continue }
            if ($line -match '^([0-9a-fA-F]{64})[ \t]+\*?(.+?)[ \t]*$') {
                $digest = $Matches[1].ToLowerInvariant()
                $entryName = $Matches[2]
                if ($entryName -eq $Filename -or $entryName -eq "./${Filename}") {
                    if (-not [string]::IsNullOrWhiteSpace($found) -and $found -ne $digest) {
                        throw "error: conflicting SHA-256 entries for ${Filename} in SHA256SUMS.txt."
                    }
                    $found = $digest
                }
            }
        }
        if ([string]::IsNullOrWhiteSpace($found)) {
            throw "error: missing SHA-256 entry for ${Filename} in SHA256SUMS.txt."
        }
        return $found
    }

    function Assert-RayWheelSha256 {
        param(
            [string]$WheelPath,
            [string]$SumsPath,
            [string]$Filename
        )
        $expected = Get-RayExpectedSha256 $SumsPath $Filename
        $actual = (Get-FileHash -LiteralPath $WheelPath -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()
        if ($actual -ne $expected) {
            throw "error: SHA-256 mismatch for ${Filename}: expected ${expected}, got ${actual}."
        }
    }

    function Add-PathFront {
        param([string]$Dir)
        if ([string]::IsNullOrWhiteSpace($Dir)) { return }
        $normDir = $Dir.Replace('/', '\').TrimEnd('\')
        if ([string]::IsNullOrWhiteSpace($normDir)) { return }
        $parts = @()
        if (-not [string]::IsNullOrWhiteSpace($env:Path)) {
            $parts = $env:Path -split ';'
        }
        foreach ($entry in $parts) {
            $normEntry = $entry.Replace('/', '\').TrimEnd('\')
            if ($normEntry.Equals($normDir, [System.StringComparison]::OrdinalIgnoreCase)) {
                return
            }
        }
        if ([string]::IsNullOrWhiteSpace($env:Path)) {
            $env:Path = $normDir
        } else {
            $env:Path = "${normDir};$env:Path"
        }
    }

    function Test-PathContainsDir {
        param(
            [string]$PathValue,
            [string]$Dir
        )
        if ([string]::IsNullOrWhiteSpace($PathValue) -or [string]::IsNullOrWhiteSpace($Dir)) { return $false }
        $normDir = $Dir.Replace('/', '\').TrimEnd('\')
        foreach ($entry in ($PathValue -split ';')) {
            $normEntry = $entry.Replace('/', '\').TrimEnd('\')
            if ($normEntry.Equals($normDir, [System.StringComparison]::OrdinalIgnoreCase)) {
                return $true
            }
        }
        return $false
    }

    function Resolve-GitHubSpec {
        param([string]$Tag)
        $hasGit = [bool](Get-Command git -ErrorAction SilentlyContinue)
        if (-not $hasGit) {
            throw "error: git is required to fall back to source install for ${Tag}."
        }
        if (-not [string]::IsNullOrWhiteSpace($Tag)) {
            return "${RepoUrl}@${Tag}"
        }
        return $RepoUrl
    }

    function Find-GitBash {
        if (-not [string]::IsNullOrWhiteSpace($env:FREEHAND_BASH)) {
            $low = $env:FREEHAND_BASH.Replace('/', '\').ToLowerInvariant()
            if ($low -notmatch '\\(system32|sysnative|windowsapps)\\' -and (Test-Path -LiteralPath $env:FREEHAND_BASH -PathType Leaf)) {
                return $env:FREEHAND_BASH
            }
        }
        $candidates = @()
        $gitCmd = Get-Command git -ErrorAction SilentlyContinue
        if ($gitCmd -and $gitCmd.Source) {
            $loc = Split-Path -Parent $gitCmd.Source
            $p1 = Split-Path -Parent $loc
            if ($p1) {
                $candidates += (Join-Path $p1 'bin\bash.exe')
                $p2 = Split-Path -Parent $p1
                if ($p2) { $candidates += (Join-Path $p2 'bin\bash.exe') }
            }
        }
        foreach ($varName in @('ProgramFiles', 'ProgramW6432', 'ProgramFiles(x86)')) {
            $val = [Environment]::GetEnvironmentVariable($varName)
            if (-not [string]::IsNullOrWhiteSpace($val)) {
                $candidates += (Join-Path $val 'Git\bin\bash.exe')
            }
        }
        if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
            $candidates += (Join-Path $env:LOCALAPPDATA 'Programs\Git\bin\bash.exe')
        }
        foreach ($cand in $candidates) {
            if (Test-Path -LiteralPath $cand -PathType Leaf) {
                return $cand
            }
        }
        return ''
    }

    function Find-WindowsBrowser {
        $candidates = @()
        foreach ($varName in @('ProgramFiles', 'ProgramW6432', 'ProgramFiles(x86)', 'LOCALAPPDATA')) {
            $root = [Environment]::GetEnvironmentVariable($varName)
            if ([string]::IsNullOrWhiteSpace($root)) { continue }
            $candidates += (Join-Path $root 'Google\Chrome\Application\chrome.exe')
            $candidates += (Join-Path $root 'Microsoft\Edge\Application\msedge.exe')
            $candidates += (Join-Path $root 'BraveSoftware\Brave-Browser\Application\brave.exe')
        }
        foreach ($cand in $candidates) {
            if (Test-Path -LiteralPath $cand -PathType Leaf) { return $cand }
        }
        foreach ($bin in @('chrome', 'msedge', 'google-chrome', 'chromium')) {
            $cmd = Get-Command $bin -ErrorAction SilentlyContinue
            if ($cmd) { return $cmd.Source }
        }
        return ''
    }

    if ($Help) {
        Show-Usage
        return
    }

    $Extra = 'all'
    if ($NoChannels -or $NoFeishu) {
        $Extra = ''
    } elseif ($Feishu) {
        $Extra = 'feishu'
    } elseif ($All) {
        $Extra = 'all'
    }

    Test-RayRepoSlug $RepoSlug

    $ReqVersion = $Version
    if ([string]::IsNullOrWhiteSpace($ReqVersion) -and -not [string]::IsNullOrWhiteSpace($env:RAY_VERSION)) {
        $ReqVersion = $env:RAY_VERSION
    }
    $ReqRef = $Ref
    if ([string]::IsNullOrWhiteSpace($ReqRef) -and -not [string]::IsNullOrWhiteSpace($env:RAY_REF)) {
        $ReqRef = $env:RAY_REF
    }

    $ForceGitHub = [bool]$GitHub
    $VersionTag = ''
    if (-not [string]::IsNullOrWhiteSpace($ReqVersion)) {
        $VersionTag = Normalize-RayTag $ReqVersion
        $ForceGitHub = $true
    }
    if (-not [string]::IsNullOrWhiteSpace($ReqRef)) {
        $ReqRef = $ReqRef.Trim()
        if ($ReqRef.Contains('..') -or $ReqRef -match '[^A-Za-z0-9._/+:-]') {
            throw "error: invalid git ref: ${ReqRef}"
        }
        $ForceGitHub = $true
    }

    $RunSetup = [bool]$Setup
    $SkipSetup = [bool]$NoSetup
    if (-not [string]::IsNullOrWhiteSpace($FromBackup)) {
        $RunSetup = $true
        $SkipSetup = $false
    }

    $CallerPath = $env:Path
    $Spec = $env:FREEHAND_INSTALL_SPEC
    $UseWheelRelease = $false
    if ([string]::IsNullOrWhiteSpace($Spec)) {
        if ($ForceGitHub) {
            if (-not [string]::IsNullOrWhiteSpace($ReqRef)) {
                if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
                    throw "error: git is required to install from non-release ref: ${ReqRef}"
                }
                $Spec = "${RepoUrl}@${ReqRef}"
            } else {
                $UseWheelRelease = $true
            }
        } elseif (-not [string]::IsNullOrWhiteSpace($PSScriptRoot) -and
                  (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'pyproject.toml')) -and
                  (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'src\freehand\__init__.py'))) {
            $Spec = $PSScriptRoot
        } else {
            $UseWheelRelease = $true
        }
    }

    if ($Editable -and $UseWheelRelease) {
        if ($IsZh) {
            throw (Format-RayText (
                    '\u9519\u8bef\uff1a-Editable \u9700\u8981\u672c\u5730\u6e90\u7801\u76ee\u5f55\uff0c\u5f53\u524d' +
                    '\u4e3a GitHub Release \u5b89\u88c5\u3002'
                ))
        }
        throw 'error: -Editable requires a local checkout path, got GitHub Release install.'
    }

    $IsRemote = ($Spec -match '^(git\+|https?://|ssh://)')
    if ($Editable -and $IsRemote) {
        if ($IsZh) {
            throw (Format-RayText (
                    '\u9519\u8bef\uff1a-Editable \u9700\u8981\u672c\u5730\u6e90\u7801\u76ee\u5f55\uff0c\u5f53\u524d' +
                    '\u6765\u6e90\u4e3a\uff1a{0}'
                ) @($Spec))
        }
        throw "error: -Editable requires a local checkout path, got: ${Spec}"
    }

    $ExtraSuffix = ''
    if (-not [string]::IsNullOrWhiteSpace($Extra)) {
        $ExtraSuffix = "[${Extra}]"
    }

    $InstallSpec = $Spec
    if (-not $UseWheelRelease -and -not [string]::IsNullOrWhiteSpace($Extra) -and $InstallSpec -notmatch '\[[^\]]+\]') {
        if ($IsRemote) {
            $InstallSpec = "${DistName}[${Extra}] @ ${Spec}"
        } else {
            $InstallSpec = "${Spec}[${Extra}]"
        }
    }

    $HasUv = $false
    if (Get-Command uv -ErrorAction SilentlyContinue) {
        $HasUv = $true
    } else {
        $uvCandidates = @()
        if (-not [string]::IsNullOrWhiteSpace($env:XDG_BIN_HOME)) {
            $uvCandidates += (Join-Path $env:XDG_BIN_HOME 'uv.exe')
        }
        if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
            $uvCandidates += (Join-Path $env:USERPROFILE '.local\bin\uv.exe')
            $uvCandidates += (Join-Path $env:USERPROFILE '.cargo\bin\uv.exe')
        }
        foreach ($uvExe in $uvCandidates) {
            if (Test-Path -LiteralPath $uvExe -PathType Leaf) {
                Add-PathFront (Split-Path -Parent $uvExe)
                $HasUv = $true
                break
            }
        }
    }

    $UvArgs = @('tool', 'install', '--force')
    if ($Upgrade) {
        $UvArgs += @('--reinstall', '--upgrade')
    }
    $UvArgs += @('--python', $PythonSpec)
    if ($Editable) {
        $UvArgs += '--editable'
    }
    $UvArgs += $InstallSpec

    function Format-DisplayArgs {
        param([string[]]$ArgList)
        $rendered = @()
        foreach ($a in $ArgList) {
            if ($a -match '[\s><@\[\]]') {
                $rendered += ('"' + $a.Replace('"', '\"') + '"')
            } else {
                $rendered += $a
            }
        }
        return ($rendered -join ' ')
    }

    if ($DryRun) {
        if (-not $HasUv -and -not $NoAutoUv) {
            Write-Host 'irm https://astral.sh/uv/install.ps1 | iex'
        }
        if ($UseWheelRelease) {
            if (-not [string]::IsNullOrWhiteSpace($VersionTag)) {
                $dryTag = $VersionTag
                $dryVer = Convert-TagToVersion $VersionTag
            } else {
                $dryTag = '<latest>'
                $dryVer = '<ver>'
                Write-Host "resolve latest tag via ${GitHubBase}/${RepoSlug}/releases/latest (API fallback: ${ApiBase}/repos/${RepoSlug}/releases/latest)"
            }
            $dryWhl = "${WheelPrefix}-${dryVer}-py3-none-any.whl"
            Write-Host "download ${GitHubBase}/${RepoSlug}/releases/download/${dryTag}/${dryWhl}"
            Write-Host "verify SHA-256 against ${GitHubBase}/${RepoSlug}/releases/download/${dryTag}/SHA256SUMS.txt"
            Write-Host "uv tool install --force --reinstall --no-cache --python `"${PythonSpec}`" `"<tmp>\${dryWhl}${ExtraSuffix}`""
        } else {
            Write-Host ("uv " + (Format-DisplayArgs $UvArgs))
        }
        Write-Host 'uv tool update-shell'
        Write-Host 'ray --version'
        if (-not $SkipSetup) {
            if (-not [string]::IsNullOrWhiteSpace($FromBackup)) {
                Write-Host "ray setup --from-backup `"${FromBackup}`""
            } elseif ($RunSetup) {
                Write-Host 'ray setup'
            }
        }
        return
    }

    if (-not $HasUv) {
        if ($NoAutoUv) {
            if ($IsZh) {
                throw (Format-RayText (
                        '\u9519\u8bef\uff1a\u5b89\u88c5 Ray\uff08\u6587\u9cd0\uff09\u9700\u8981 uv\u3002\u8bf7\u5148' +
                        '\u8fd0\u884c\uff1airm https://astral.sh/uv/install.ps1 | iex'
                    ))
            }
            throw "error: uv is required to install Ray. Install uv first with: irm https://astral.sh/uv/install.ps1 | iex"
        }
        if ($IsZh) {
            Write-Host (Format-RayText '\u6b63\u5728\u81ea\u52a8\u5b89\u88c5 uv...')
        } else {
            Write-Host 'Installing uv...'
        }
        Invoke-RestMethod -Uri 'https://astral.sh/uv/install.ps1' | Invoke-Expression
        if (-not [string]::IsNullOrWhiteSpace($env:XDG_BIN_HOME)) {
            Add-PathFront $env:XDG_BIN_HOME
        }
        if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
            Add-PathFront (Join-Path $env:USERPROFILE '.local\bin')
            Add-PathFront (Join-Path $env:USERPROFILE '.cargo\bin')
        }
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
            if ($IsZh) {
                throw (Format-RayText (
                        '\u9519\u8bef\uff1auv \u5b89\u88c5\u5df2\u5b8c\u6210\uff0c\u4f46\u5728 PATH \u4e2d\u672a\u627e' +
                        '\u5230 uv\u3002\u8bf7\u91cd\u5f00 PowerShell \u540e\u91cd\u8bd5\u3002'
                    ))
            }
            throw 'error: uv installation finished, but uv was not found on PATH. Reopen PowerShell and retry.'
        }
    }

    if ($UseWheelRelease) {
        $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("ray-install-" + [System.Guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $tmpDir -Force | Out-Null
        try {
            if ([string]::IsNullOrWhiteSpace($VersionTag)) {
                $VersionTag = Resolve-RayLatestTag $RepoSlug $GitHubBase $ApiBase
            }
            $wheelVer = Convert-TagToVersion $VersionTag
            $wheelName = "${WheelPrefix}-${wheelVer}-py3-none-any.whl"
            $wheelPath = Join-Path $tmpDir $wheelName
            $wheelUrl = "${GitHubBase}/${RepoSlug}/releases/download/${VersionTag}/${wheelName}"
            $sumsPath = Join-Path $tmpDir 'SHA256SUMS.txt'
            $sumsUrl = "${GitHubBase}/${RepoSlug}/releases/download/${VersionTag}/SHA256SUMS.txt"

            $wheelStatus = Invoke-RayDownload $wheelUrl $wheelPath 180
            if ($wheelStatus -eq 404) {
                if (Get-Command git -ErrorAction SilentlyContinue) {
                    Write-Host "Release wheel ${wheelName} not found (HTTP 404); falling back to git source ${RepoUrl}@${VersionTag}..."
                    $gitSpec = "${RepoUrl}@${VersionTag}"
                    if (-not [string]::IsNullOrWhiteSpace($Extra)) {
                        $gitSpec = "${DistName}[${Extra}] @ ${gitSpec}"
                    }
                    $UvArgs = @('tool', 'install', '--force', '--reinstall', '--no-cache', '--python', $PythonSpec, $gitSpec)
                } else {
                    throw "error: release asset ${wheelName} not found (HTTP 404) at ${wheelUrl}, and git is not installed."
                }
            } else {
                $sumsStatus = Invoke-RayDownload $sumsUrl $sumsPath 60
                if ($sumsStatus -ne 200) {
                    throw (Format-RayProxyHint 'error: failed to download SHA256SUMS.txt; aborting before install' "HTTP ${sumsStatus} from ${sumsUrl}")
                }
                Assert-RayWheelSha256 $wheelPath $sumsPath $wheelName
                $wheelFullPath = [System.IO.Path]::GetFullPath($wheelPath)
                if (-not [string]::IsNullOrWhiteSpace($Extra)) {
                    $wheelUri = ([System.Uri]$wheelFullPath).AbsoluteUri
                    $wheelSpec = "${DistName}[${Extra}] @ ${wheelUri}"
                } else {
                    $wheelSpec = $wheelFullPath
                }
                $UvArgs = @('tool', 'install', '--force', '--reinstall', '--no-cache', '--python', $PythonSpec, $wheelSpec)
            }

            $global:LASTEXITCODE = 0
            & uv @UvArgs
            if ($LASTEXITCODE -ne 0) {
                if ($IsZh) {
                    throw (Format-RayText (
                            '\u9519\u8bef\uff1auv \u5b89\u88c5 Ray\uff08\u6587\u9cd0\uff09\u5931\u8d25\uff08\u9000\u51fa\u7801' +
                            ' {0}\uff09\u3002'
                        ) @($LASTEXITCODE))
                }
                throw "error: uv could not install Ray (exit code ${LASTEXITCODE})."
            }
        } finally {
            if (Test-Path -LiteralPath $tmpDir) {
                Remove-Item -LiteralPath $tmpDir -Recurse -Force -ErrorAction SilentlyContinue
            }
        }
    } else {
        $global:LASTEXITCODE = 0
        & uv @UvArgs
        if ($LASTEXITCODE -ne 0) {
            if ($IsZh) {
                throw (Format-RayText (
                        '\u9519\u8bef\uff1auv \u5b89\u88c5 Ray\uff08\u6587\u9cd0\uff09\u5931\u8d25\uff08\u9000\u51fa\u7801' +
                        ' {0}\uff09\u3002'
                    ) @($LASTEXITCODE))
            }
            throw "error: uv could not install Ray (exit code ${LASTEXITCODE})."
        }
    }

    $binDir = ''
    try {
        $rawBin = & uv tool dir --bin 2>$null
        if ($rawBin) {
            $binDir = ($rawBin | Select-Object -First 1).ToString().Trim()
        }
    } catch {
    }
    if ([string]::IsNullOrWhiteSpace($binDir)) {
        if (-not [string]::IsNullOrWhiteSpace($env:UV_TOOL_BIN_DIR)) {
            $binDir = $env:UV_TOOL_BIN_DIR
        } elseif (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
            $binDir = Join-Path $env:USERPROFILE '.local\bin'
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($binDir)) {
        $binDir = $binDir.Replace('/', '\')
        Add-PathFront $binDir
    }

    if (-not (Test-PathContainsDir $CallerPath $binDir) -and [string]::IsNullOrWhiteSpace($env:UV_TOOL_BIN_DIR)) {
        try {
            & uv tool update-shell 2>$null | Out-Null
        } catch {
        }
    }

    Write-Host ''
    if ($Upgrade) {
        if ($IsZh) {
            Write-Host (Format-RayText (
                    'Ray\uff08\u6587\u9cd0\uff09\u5df2\u5347\u7ea7\u5230 {0}\uff08\u4fdd\u7559\u5df2\u6709 ~/.ray-fh' +
                    '\uff09\u3002'
                ) @($binDir))
        } else {
            Write-Host (Format-RayText 'Ray (\u6587\u9cd0) upgraded in {0} (existing ~/.ray-fh preserved).' @($binDir))
        }
    } else {
        if ($IsZh) {
            Write-Host (Format-RayText 'Ray\uff08\u6587\u9cd0\uff09\u5df2\u5b89\u88c5\u5230 {0}\u3002' @($binDir))
        } else {
            Write-Host (Format-RayText 'Ray (\u6587\u9cd0) installed into {0}.' @($binDir))
        }
    }

    $rayBin = ''
    foreach ($name in @('ray.exe', 'ray', 'freehand.exe', 'freehand', 'freehand-wx.exe')) {
        if (-not [string]::IsNullOrWhiteSpace($binDir)) {
            $cand = Join-Path $binDir $name
            if (Test-Path -LiteralPath $cand -PathType Leaf) {
                $rayBin = $cand
                break
            }
        }
    }
    if ([string]::IsNullOrWhiteSpace($rayBin)) {
        $foundRay = Get-Command ray -ErrorAction SilentlyContinue
        if (-not $foundRay) { $foundRay = Get-Command freehand -ErrorAction SilentlyContinue }
        if ($foundRay) { $rayBin = $foundRay.Source }
    }
    if (-not [string]::IsNullOrWhiteSpace($rayBin)) {
        try {
            & $rayBin --version
        } catch {
        }
    }

    if (-not (Test-PathContainsDir $CallerPath $binDir)) {
        Write-Host ''
        if ($IsZh) {
            Write-Host (Format-RayText (
                    '  \u5df2\u5c1d\u8bd5\u6267\u884c uv tool update-shell\uff1b\u82e5\u65b0\u7ec8\u7aef\u4ecd\u627e' +
                    '\u4e0d\u5230 ray\uff0c\u8bf7\u5c06 {0} \u52a0\u5165 PATH \u6216\u91cd\u5f00 PowerShell\u3002'
                ) @($binDir))
        } else {
            Write-Host "  Attempted uv tool update-shell; reopen PowerShell (or add ${binDir} to PATH) for future terminals."
        }
    }

    Write-Host ''
    $gitBash = Find-GitBash
    $browserExe = Find-WindowsBrowser
    $hasNpx = [bool](Get-Command npx -ErrorAction SilentlyContinue)
    $hasCua = [bool](Get-Command cua-driver -ErrorAction SilentlyContinue)
    if (-not $hasCua -and -not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $cuaLocal = Join-Path $env:USERPROFILE '.local\bin\cua-driver.exe'
        $hasCua = Test-Path -LiteralPath $cuaLocal -PathType Leaf
    }

    if ($IsZh) {
        Write-Host (Format-RayText '\u5bbf\u4e3b\u673a\u80fd\u529b\u68c0\u6d4b\uff1a')
        Write-Host (Format-RayText '  - \u684c\u9762\u73af\u5883\uff1aWindows GUI \u53ef\u7528')
        Write-Host (Format-RayText (
                '  - \u540e\u53f0\u670d\u52a1\uff1aWindows \u4efb\u52a1\u8ba1\u5212\uff08\u514d\u7ba1\u7406\u5458 ONLO' +
                'GON\uff0c\u5931\u8d25\u81ea\u52a8\u56de\u9000 Startup \u6587\u4ef6\u5939\uff09'
            ))
        if (-not [string]::IsNullOrWhiteSpace($gitBash)) {
            Write-Host (Format-RayText '  - Shell \u73af\u5883\uff1a\u5df2\u68c0\u6d4b\u5230 Git Bash\uff08{0}\uff09' @($gitBash))
        } else {
            Write-Host (Format-RayText (
                    '  - Shell \u73af\u5883\uff1a\u672a\u68c0\u6d4b\u5230 Git Bash\uff08\u8fd0\u884c\u547d\u4ee4\u9700' +
                    '\u5148\u5b89\u88c5\uff1awinget install --id Git.Git -e\uff09'
                ))
        }
        if ($hasCua) {
            Write-Host (Format-RayText '  - \u684c\u9762\u63a7\u5236\uff1a\u5df2\u627e\u5230 cua-driver')
        } else {
            Write-Host (Format-RayText (
                    '  - \u684c\u9762\u63a7\u5236\uff1a\u672a\u5b89\u88c5 cua-driver\uff08\u539f\u751f\u684c\u9762 GUI' +
                    ' \u81ea\u52a8\u5316\u53ef\u9009\u9879\uff09'
                ))
        }
        if (-not [string]::IsNullOrWhiteSpace($browserExe)) {
            $browserNote = Format-RayText '\u5df2\u68c0\u6d4b\u5230 Chrome/Edge/Brave'
        } else {
            $browserNote = Format-RayText '\u672a\u68c0\u6d4b\u5230 Chrome/Edge/Brave'
        }
        if ($hasNpx) {
            $browserNote = Format-RayText (
                    '{0}\uff1bnpx \u5df2\u5c31\u7eea\uff08\u53ef\u901a\u8fc7\u4ee5\u4e0b\u547d\u4ee4\u6dfb\u52a0 Playw' +
                    'right MCP\uff1aray mcp add playwright --persistent -- npx -y @playwright/mcp@latest\uff09'
                ) @($browserNote)
        }
        Write-Host (Format-RayText '  - \u6d4f\u89c8\u5668\uff1a{0}' @($browserNote))
    } else {
        Write-Host 'Host capabilities check:'
        Write-Host '  - Desktop: Windows GUI available'
        Write-Host '  - Service: Windows Task Scheduler (admin-free ONLOGON, Startup folder fallback)'
        if (-not [string]::IsNullOrWhiteSpace($gitBash)) {
            Write-Host "  - Shell: Git Bash found (${gitBash})"
        } else {
            Write-Host '  - Shell: Git Bash not found (required for agent commands: winget install --id Git.Git -e)'
        }
        if ($hasCua) {
            Write-Host '  - Desktop control: cua-driver found'
        } else {
            Write-Host '  - Desktop control: cua-driver not installed (optional for native GUI automation)'
        }
        if (-not [string]::IsNullOrWhiteSpace($browserExe)) {
            $browserNote = 'Chrome/Edge/Brave found'
        } else {
            $browserNote = 'no Chrome/Edge/Brave detected'
        }
        if ($hasNpx) {
            $browserNote = "${browserNote}; npx ready (add Playwright MCP with: ray mcp add playwright --persistent -- npx -y @playwright/mcp@latest)"
        }
        Write-Host "  - Browser: ${browserNote}"
    }

    Write-Host ''
    if ($IsZh) {
        Write-Host (Format-RayText (
                '\u5feb\u901f\u5f00\u59cb\uff08Ray / \u6587\u9cd0\uff1b\u517c\u5bb9\u522b\u540d\uff1afreehand\u3001fre' +
                'ehand-wx\uff09\uff1a'
            ))
        Write-Host (Format-RayText (
                '  - \u5f15\u5bfc\u5f0f\u914d\u7f6e\uff1a  ray setup                             # \u521d\u59cb\u5316' +
                '\u5bb6\u76ee\u5f55\u3001\u6a21\u578b\u3001\u901a\u9053\u3001\u4e3b\u52a8\u5fc3\u8df3\u4e0e\u5e38' +
                '\u9a7b\u670d\u52a1'
            ))
        Write-Host (Format-RayText (
                '  - \u9009\u62e9\u6a21\u578b\uff1a    ray model                             # \u5207\u6362\u6a21' +
                '\u578b/\u8ba2\u9605\u914d\u7f6e\u4e0e\u81ea\u5b9a\u4e49\u7b2c\u4e09\u65b9 API'
            ))
        Write-Host (Format-RayText (
                '  - \u767b\u5f55\u6001\u603b\u89c8\uff1a  ray auth status                       # \u67e5\u770b\u5df2' +
                '\u767b\u5f55 CLI \u4e0e API Key \u72b6\u6001\uff08\u8131\u654f\uff09'
            ))
        Write-Host (Format-RayText (
                '  - \u7efc\u5408\u4f53\u68c0\uff1a    ray doctor                            # \u68c0\u67e5\u8fd0' +
                '\u884c\u73af\u5883\u3001Git Bash\u3001\u52a9\u624b\u76ee\u5f55\u4e0e\u5b88\u62a4\u8fdb\u7a0b'
            ))
        Write-Host (Format-RayText (
                '  - \u5f00\u673a\u81ea\u542f\uff1a    ray gateway service-config --install  # \u514d\u7ba1\u7406' +
                '\u5458\u6ce8\u518c 7x24 \u540e\u53f0\u670d\u52a1\uff08\u9759\u9ed8\u65e0\u9ed1\u6846\uff09'
            ))
    } else {
        Write-Host (Format-RayText 'Quickstart (Ray / \u6587\u9cd0; compatible aliases: freehand, freehand-wx):')
        Write-Host '  - Guided setup:   ray setup                             # home, model, channels, living presets, 24x7 service'
        Write-Host '  - Model picker:   ray model                             # switch model/subscription profile or custom API'
        Write-Host '  - Auth overview:  ray auth status                       # inspect logged-in CLIs & API keys (redacted)'
        Write-Host '  - Health check:   ray doctor                            # verify environment, Git Bash, home & daemon'
        Write-Host '  - Auto-start:     ray gateway service-config --install  # admin-free silent 24x7 Windows service'
    }

    $IsCi = ($env:CI -match '^(?i)(true|1)$')
    if (-not $SkipSetup -and -not $IsCi -and -not [string]::IsNullOrWhiteSpace($rayBin)) {
        if (-not [string]::IsNullOrWhiteSpace($FromBackup)) {
            Write-Host ''
            & $rayBin setup --from-backup $FromBackup
        } elseif ($RunSetup) {
            Write-Host ''
            & $rayBin setup
        } elseif (-not $Upgrade -and [Environment]::UserInteractive) {
            $isRedirected = $true
            try {
                $isRedirected = ([Console]::IsInputRedirected -or [Console]::IsOutputRedirected)
            } catch {
                $isRedirected = $true
            }
            if (-not $isRedirected) {
                Write-Host ''
                if ($IsZh) {
                    $reply = Read-Host (Format-RayText (
                            '\u73b0\u5728\u8fd0\u884c\u4ea4\u4e92\u5f0f\u914d\u7f6e\u5411' +
                            '\u5bfc\u5417\uff1f[Y/n]'
                        ))
                } else {
                    $reply = Read-Host 'Run interactive setup now? [Y/n]'
                }
                if ([string]::IsNullOrWhiteSpace($reply) -or $reply -match '^(?i)(y|yes)$') {
                    & $rayBin setup
                }
            }
        }
    }

}

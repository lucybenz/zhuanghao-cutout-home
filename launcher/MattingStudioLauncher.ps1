Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$SettingsPath = Join-Path $Root "config\launcher.json"
$script:Process = $null

function Load-Settings {
    if (Test-Path $SettingsPath) {
        try { return Get-Content $SettingsPath -Raw | ConvertFrom-Json } catch {}
    }
    return [pscustomobject]@{ Port = 18081; HostMode = "local" }
}

function Save-Settings($Port, $HostMode) {
    $dir = Split-Path -Parent $SettingsPath
    if (!(Test-Path $dir)) { New-Item -ItemType Directory -Path $dir | Out-Null }
    @{ Port = $Port; HostMode = $HostMode } | ConvertTo-Json | Set-Content -Path $SettingsPath -Encoding UTF8
}

function Get-LanAddress {
    $ip = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notlike "127.*" -and $_.PrefixOrigin -ne "WellKnown" } |
        Select-Object -First 1 -ExpandProperty IPAddress
    if (!$ip) { $ip = "LAN-IP" }
    return $ip
}

function Update-Addresses {
    $port = [int]$PortBox.Value
    $localUrl = "http://127.0.0.1:$port"
    $lanUrl = "http://$(Get-LanAddress):$port"
    $LocalLink.Text = $localUrl
    $LanLink.Text = $lanUrl
}

$settings = Load-Settings
$form = New-Object Windows.Forms.Form
$form.Text = "Zhuanghao Cutout Launcher"
$form.Size = New-Object Drawing.Size(520, 360)
$form.StartPosition = "CenterScreen"
$form.Font = New-Object Drawing.Font("Microsoft YaHei UI", 10)

$title = New-Object Windows.Forms.Label
$title.Text = "Zhuanghao Cutout Home Service"
$title.Font = New-Object Drawing.Font("Microsoft YaHei UI", 15, [Drawing.FontStyle]::Bold)
$title.AutoSize = $true
$title.Location = New-Object Drawing.Point(24, 22)
$form.Controls.Add($title)

$portLabel = New-Object Windows.Forms.Label
$portLabel.Text = "Port"
$portLabel.Location = New-Object Drawing.Point(28, 78)
$portLabel.AutoSize = $true
$form.Controls.Add($portLabel)

$PortBox = New-Object Windows.Forms.NumericUpDown
$PortBox.Minimum = 1024
$PortBox.Maximum = 65535
$PortBox.Value = [decimal]$settings.Port
$PortBox.Location = New-Object Drawing.Point(84, 74)
$PortBox.Width = 110
$PortBox.Add_ValueChanged({ Update-Addresses })
$form.Controls.Add($PortBox)

$LocalRadio = New-Object Windows.Forms.RadioButton
$LocalRadio.Text = "Local"
$LocalRadio.Location = New-Object Drawing.Point(230, 76)
$LocalRadio.AutoSize = $true
$LocalRadio.Checked = $settings.HostMode -ne "lan"
$form.Controls.Add($LocalRadio)

$LanRadio = New-Object Windows.Forms.RadioButton
$LanRadio.Text = "LAN"
$LanRadio.Location = New-Object Drawing.Point(330, 76)
$LanRadio.AutoSize = $true
$LanRadio.Checked = $settings.HostMode -eq "lan"
$LanRadio.Add_CheckedChanged({ Update-Addresses })
$form.Controls.Add($LanRadio)

$status = New-Object Windows.Forms.Label
$status.Text = "Status: stopped"
$status.Location = New-Object Drawing.Point(28, 120)
$status.Size = New-Object Drawing.Size(450, 24)
$form.Controls.Add($status)

$LocalLink = New-Object Windows.Forms.TextBox
$LocalLink.Location = New-Object Drawing.Point(28, 158)
$LocalLink.Size = New-Object Drawing.Size(450, 28)
$LocalLink.ReadOnly = $true
$form.Controls.Add($LocalLink)

$LanLink = New-Object Windows.Forms.TextBox
$LanLink.Location = New-Object Drawing.Point(28, 194)
$LanLink.Size = New-Object Drawing.Size(450, 28)
$LanLink.ReadOnly = $true
$form.Controls.Add($LanLink)

$StartBtn = New-Object Windows.Forms.Button
$StartBtn.Text = "Start"
$StartBtn.Location = New-Object Drawing.Point(28, 244)
$StartBtn.Size = New-Object Drawing.Size(100, 38)
$form.Controls.Add($StartBtn)

$StopBtn = New-Object Windows.Forms.Button
$StopBtn.Text = "Stop"
$StopBtn.Location = New-Object Drawing.Point(140, 244)
$StopBtn.Size = New-Object Drawing.Size(100, 38)
$form.Controls.Add($StopBtn)

$OpenBtn = New-Object Windows.Forms.Button
$OpenBtn.Text = "Open"
$OpenBtn.Location = New-Object Drawing.Point(252, 244)
$OpenBtn.Size = New-Object Drawing.Size(100, 38)
$form.Controls.Add($OpenBtn)

$CopyBtn = New-Object Windows.Forms.Button
$CopyBtn.Text = "Copy URL"
$CopyBtn.Location = New-Object Drawing.Point(364, 244)
$CopyBtn.Size = New-Object Drawing.Size(100, 38)
$form.Controls.Add($CopyBtn)

$hint = New-Object Windows.Forms.Label
$hint.Text = "If LAN mode is blocked, allow Python in Windows Firewall."
$hint.Location = New-Object Drawing.Point(28, 296)
$hint.Size = New-Object Drawing.Size(450, 22)
$hint.ForeColor = [Drawing.Color]::DimGray
$form.Controls.Add($hint)

$StartBtn.Add_Click({
    if ($script:Process -and !$script:Process.HasExited) {
        $status.Text = "Status: running"
        return
    }
    $port = [int]$PortBox.Value
    $hostMode = if ($LanRadio.Checked) { "lan" } else { "local" }
    $hostName = if ($LanRadio.Checked) { "0.0.0.0" } else { "127.0.0.1" }
    Save-Settings $port $hostMode
    $args = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", "scripts\start_server.ps1", "-HostName", $hostName, "-Port", "$port")
    $script:Process = Start-Process -FilePath "powershell.exe" -ArgumentList $args -WorkingDirectory $Root -PassThru -WindowStyle Hidden
    Start-Sleep -Milliseconds 600
    $status.Text = "Status: running"
    Update-Addresses
})

$StopBtn.Add_Click({
    if ($script:Process -and !$script:Process.HasExited) {
        Stop-Process -Id $script:Process.Id -Force -ErrorAction SilentlyContinue
    }
    $port = [int]$PortBox.Value
    Get-NetTCPConnection -LocalPort $port -ErrorAction SilentlyContinue |
        Where-Object { $_.State -eq "Listen" } |
        ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }
    $status.Text = "Status: stopped"
})

$OpenBtn.Add_Click({ Start-Process $LocalLink.Text })
$CopyBtn.Add_Click({
    if ($LanRadio.Checked) { [Windows.Forms.Clipboard]::SetText($LanLink.Text) } else { [Windows.Forms.Clipboard]::SetText($LocalLink.Text) }
})

$form.Add_FormClosing({
    if ($script:Process -and !$script:Process.HasExited) {
        Stop-Process -Id $script:Process.Id -Force -ErrorAction SilentlyContinue
    }
})

Update-Addresses
[void]$form.ShowDialog()

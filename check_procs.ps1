Get-CimInstance Win32_Process -Filter "name='python.exe'" | Where-Object { $_.CommandLine -like '*stego_api_server*' } | Select-Object ProcessId,CommandLine | Format-List

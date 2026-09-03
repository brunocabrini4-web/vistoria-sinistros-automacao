Set objShell = CreateObject("WScript.Shell")
Set objFSO = CreateObject("Scripting.FileSystemObject")

strPython = "C:\Users\bruno\anaconda3\python.exe"
strScript = "-m streamlit run ""C:\Users\bruno\.gemini\antigravity\scratch\vistoria-sinistros-automacao\app.py"" --server.port 8501 --server.headless true --server.address localhost"

objShell.Run strPython & " " & strScript, 0, False

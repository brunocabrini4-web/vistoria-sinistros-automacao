@echo off
title Central de Regulacao de Sinistros - IA
echo ======================================================
echo    Iniciando a Central de Regulacao Inteligente
echo ======================================================
echo.
echo Abra o navegador em: http://localhost:8501
echo.
"C:\Users\bruno\anaconda3\python.exe" -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
pause

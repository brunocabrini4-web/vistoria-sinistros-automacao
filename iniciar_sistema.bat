@echo off
title Sistema de Vistoria FGV - IA

echo ============================================
echo  SISTEMA DE VISTORIA E REGULACAO COM IA
echo  MBA em Inteligencia Artificial - FGV
echo ============================================
echo.

REM Verifica se ja esta rodando na porta 8501
netstat -an | find "8501" | find "LISTENING" >nul 2>&1
if %errorlevel% == 0 (
    echo [OK] Sistema JA ESTA RODANDO!
    echo.
    echo Abrindo navegador em http://localhost:8501
    start http://localhost:8501
    echo.
    echo Pressione qualquer tecla para fechar esta janela...
    pause >nul
    exit
)

echo [..] Iniciando o sistema, aguarde...
echo.

REM Inicia o Streamlit em background
start /B "" "C:\Users\bruno\anaconda3\python.exe" -m streamlit run "C:\Users\bruno\.gemini\antigravity\scratch\vistoria-sinistros-automacao\app.py" --server.port 8501 --server.headless true --server.address localhost --browser.gatherUsageStats false

REM Aguarda o servidor subir (tenta por 30 segundos)
set /a tentativa=0
:aguardar
set /a tentativa+=1
timeout /t 2 /nobreak >nul
netstat -an | find "8501" | find "LISTENING" >nul 2>&1
if %errorlevel% == 0 goto online
if %tentativa% LSS 15 (
    echo [..] Aguardando... ^(%tentativa%/15^)
    goto aguardar
)

echo [ERRO] O sistema demorou para iniciar. Tente novamente.
pause
exit

:online
echo.
echo ============================================
echo  [OK] SISTEMA ONLINE!
echo  Acesse: http://localhost:8501
echo ============================================
echo.
echo Abrindo o navegador automaticamente...
start http://localhost:8501
echo.
echo IMPORTANTE: Nao feche esta janela!
echo O sistema funciona enquanto esta janela estiver aberta.
echo Para encerrar o sistema, feche esta janela.
echo.
pause

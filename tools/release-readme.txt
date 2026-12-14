fastgguf - run GGUF language models locally

Windows:
  1. Download a .gguf model (for example Qwen2.5 1.5B Instruct Q4_K_M from Hugging Face).
  2. Drag the .gguf file onto chat.bat   -> chat in a terminal window
     or drag it onto server.bat          -> web chat opens at http://localhost:8080
     Both ask whether to run on the CPU or the graphics card (Enter = automatic).
  3. Optional check:  fastgguf.exe selftest

Commands:
  fastgguf chat    model.gguf [ctx]
  fastgguf serve   model.gguf [model2.gguf ...] [port] [ctx]
  fastgguf inspect model.gguf
  fastgguf gpu
  fastgguf selftest
  chat and serve: --device auto | cpu | gpu | <GPU number> | ask

Works on any 64-bit Intel / AMD CPU: the program picks the fastest kernels your CPU supports
(AVX-512 VNNI, AVX-VNNI, AVX2, or plain x86-64 on CPUs from before 2013, which is much slower).
Full documentation: https://github.com/REPO

"""`python -m satcore ...` 的入口。

用 run() 而不是 sys.exit(main())：在 IPython/Jupyter 里 sys.exit 会被拦下
并打印 "To exit: use 'exit', 'quit', or Ctrl-D." 的警告，run() 里已经处理了。
"""

from .cli import run

if __name__ == "__main__":
    run()

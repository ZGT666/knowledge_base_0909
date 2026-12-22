import argparse
from pathlib import Path
from tempfile import mkdtemp

from processor.import_processor.base import setup_logging
from processor.import_processor.nodes.node_pdf_to_md import NodePDFToMD
from processor.import_processor.nodes.node_md_img import NodeMDImg


if __name__ == "__main__":
    # 1. 初始化日志
    setup_logging()

    # 2. 获取项目根目录
    project_root = Path(__file__).resolve().parent.parent

    # 3. 设置PDF源文件路径和输出目录
    doc_dir = project_root.parent / "doc"
    parser = argparse.ArgumentParser(description="测试 Markdown 图片处理节点")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--pdf", type=Path, help="指定待转换的 PDF")
    source.add_argument("--md", type=Path, help="使用已有 Markdown 和同级 images 目录，跳过 MinerU")
    args = parser.parse_args()
    output_dir = project_root / "test_output"
    if args.pdf is not None:
        # 转换节点会清空同名目录，指定新输入时隔离本次输出。
        output_dir.mkdir(exist_ok=True)
        output_dir = Path(mkdtemp(dir=output_dir, prefix="pdf_"))

    # 4. 定义初始状态
    state = {
        "file_dir": str(output_dir),
    }

    # 5. 判断是否已经完成PDF转换
    if args.md is not None:
        md_path = args.md
        if not md_path.is_file():
            parser.error(f"Markdown 文件不存在：{md_path}")
    else:
        pdf_path = args.pdf
        if pdf_path is None:
            candidates = [p for p in doc_dir.glob("*.pdf") if p.is_file()]
            if not candidates:
                parser.error(f"未找到 PDF，请将文件放入 {doc_dir} 或使用 --pdf 指定路径")
            if len(candidates) > 1:
                parser.error(f"{doc_dir} 中有多个 PDF，请使用 --pdf 指定要处理的文件")
            pdf_path = candidates[0]
        if not pdf_path.is_file():
            parser.error(f"PDF 文件不存在：{pdf_path}")
        print("选中的 PDF：", pdf_path.resolve())
        state["pdf_path"] = str(pdf_path)
        md_path = output_dir / pdf_path.stem / f"{pdf_path.stem}.md"

    if not md_path.exists():
        print("========== 开始PDF转Markdown ==========")

        pdf_node = NodePDFToMD()
        state = pdf_node(state)
        md_path = Path(state["md_path"])

        print("PDF转换完成")
        print("Markdown路径：", state["md_path"])

    else:
        print("Markdown文件已存在，跳过PDF转换")

        state["md_path"] = str(md_path)
        state["md_content"] = md_path.read_text(encoding="utf-8")

    # 6. 检查图片目录
    images_dir = md_path.parent / "images"

    if not images_dir.is_dir():
        raise FileNotFoundError(f"图片目录不存在：{images_dir}")

    images = [p for p in images_dir.iterdir() if p.is_file()]

    print("========== 图片信息 ==========")
    print("图片目录：", images_dir)
    print("图片数量：", len(images))

    if not images:
        raise ValueError("未发现图片，无法测试图片处理节点")

    # 7. 执行Markdown图片处理节点
    print("========== 开始处理Markdown图片 ==========")

    img_node = NodeMDImg()
    state = img_node(state)

    # 8. 验证处理结果
    new_md_path = Path(state["md_path"])

    if new_md_path == md_path:
        raise ValueError("未处理任何图片，请检查Markdown图片引用")

    if not new_md_path.is_file():
        raise FileNotFoundError("未生成新的Markdown文件")

    print("========== 图片处理完成 ==========")
    print("原始MD路径：", md_path)
    print("新MD路径：", new_md_path)

    # 9. 打印处理后的图片引用
    print("========== 图片处理结果 ==========")

    for line in state["md_content"].splitlines():
        if "![" in line:
            print(line)

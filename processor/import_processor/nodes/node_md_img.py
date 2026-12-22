import base64
import hashlib
import logging
import mimetypes
import os
import re
import time
from collections import deque
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.parse import quote

from langchain_openai import ChatOpenAI
from minio import Minio
from minio.deleteobjects import DeleteObject

from config.lm_config import lm_config
from config.minio_config import minio_config
from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import FileProcessingError, StateFieldError
from processor.import_processor.state import ImportGraphState


def get_minio_client():
    # 项目工具模块导入时会初始化存储桶，仅在实际上传时加载。
    from utils.minio_utils import get_minio_client as get_client

    return get_client()


def image_mime(path: str) -> str:
    return mimetypes.guess_type(path)[0] or "application/octet-stream"


class NodeMDImg(BaseNode):
    """
    MarkDown图片处理节点：多模态图片理解
    """

    name = "node_md_img"

    _request_times: deque[float] = deque()
    _rate_lock = Lock()

    @staticmethod
    def _image_pattern(filename: str) -> re.Pattern:
        # 只匹配 images 下的完整文件名，避免跨标签或覆盖远程链接。
        return re.compile(
            r"!\[(?:\\.|[^\]\\\r\n])*\]\((?:\./)?images/"
            + re.escape(filename)
            + r'(?:[ \t]+"[^"\r\n]*")?\)'
        )

    def process(self, state: ImportGraphState):
        """
        MD文件图片处理核心节点
        核心流程：
        1. 获取MD内容、文件路径、图片文件夹路径
        2. 扫描图片文件夹,筛选MD中实际引用的支持格式图片
        3. 调用多模态大模型为图片生成内容摘要
        4. 将图片上传至MinIO,替换MD中本地图片路径为MinIO访问URL,并填充图片摘要
        5. 备份原MD文件,保存处理后的新MD文件并更新状态

        :param state: md_path、md_content
        :return: md_path、md_content
        """

        # 步骤1：初始化数据,获取MD核心信息
        md_content, md_path_obj, images_dir = self._step_1_get_content(state)
        if not images_dir.is_dir():
            self.logger.info("无图片文件夹,跳过图片处理")
            return state

        # 步骤2：扫描并筛选MD中引用的图片
        target_images = self._step_2_scan_images(md_content, images_dir)
        if not target_images:
            self.logger.info("未检测到MD中引用了图片,跳过图片处理")
            return state

        # 步骤3：调用多模态大模型生成图片摘要
        summaries = self._step_3_generate_summaries(md_path_obj.stem, target_images)

        # 步骤4：上传图片至MinIO,替换MD图片路径并填充摘要
        client = get_minio_client()
        if client is None:
            raise FileProcessingError(message="MinIO 初始化失败")
        new_md_content, obsolete = self._step_4_upload_and_replace(
            client, md_path_obj.stem, target_images, summaries, md_content
        )

        # 步骤5：备份并保存新MD文件
        new_md_file_name = self._step_5_backup_new_md_file(
            state["md_path"], new_md_content
        )

        self._remove_obsolete(client, obsolete)

        # 步骤6：更新state状态值
        state["md_content"] = new_md_content
        state["md_path"] = new_md_file_name

        return state

    def _step_1_get_content(self, state: ImportGraphState) -> tuple[str, Path, Path]:
        """
        从全局状态中提取并初始化MD处理所需核心数据
        :param state: 流程全局状态对象
        :return: 元组(MD文件内容, MD文件路径, 图片文件夹路径)
        :raise FileProcessingError: 当状态中无有效MD文件路径时抛出
        """

        # 参数非空判断
        md_path = state.get("md_path")
        if not md_path:
            raise StateFieldError(field_name="md_path", expected_type=str)

        # 路径转化
        md_path_obj = Path(md_path)

        # 检查MD文件的有效性
        if not md_path_obj.is_file():
            raise FileProcessingError(message=f"MD文件{md_path_obj.name}不存在")

        # 获取md_content
        md_content = state.get("md_content")
        if not isinstance(md_content, str):
            raise StateFieldError(field_name="md_content", expected_type=str)

        # 组装图片文件夹路径：图片文件夹固定为MD文件同级的images目录
        images_dir = md_path_obj.parent / "images"

        return md_content, md_path_obj, images_dir

    def _step_2_scan_images(
        self, md_content: str, images_dir: Path
    ) -> list[tuple[str, str, tuple[str, str]]]:
        """
        扫描图片文件夹,过滤出「支持格式+MD中实际引用」的图片,组装处理元数据
        :param md_content: MD文件完整内容
        :param images_dir: 图片文件夹路径对象
        :return: 待处理图片列表,每个元素为(图片文件名, 图片完整路径, 图片上下文)元组
        """
        # 1. 定义待处理图片列表
        target_images = []

        for image_file in os.listdir(images_dir):
            if not (images_dir / image_file).is_file():
                continue
            # 过滤无效后缀
            file_ext = os.path.splitext(image_file)[1].lower()
            if file_ext not in self.config.image_extensions:
                self.logger.warning(f"图片格式不支持,跳过：{image_file}")
                continue
            # 1.2 组装图片完整路径并转成字符串
            img_path = str(images_dir / image_file)

            # 1.3 查找图片在MD中的引用上下文
            context = self._find_image_in_md(md_content, image_file)

            # 过滤MD中未引用的图片
            if not context:
                self.logger.warning(f"图片未在MD中引用,跳过处理：{image_file}")
                continue

            # 1.4 组装待处理图片元数据,取第一个匹配的图片上下文
            target_images.append((image_file, img_path, context))

        return target_images

    def _find_image_in_md(
        self, md_content: str, image_file: str, context_len: int = 100
    ) -> tuple[str, str] | None:
        """返回第一处本地图片引用的上下文。"""
        pattern = self._image_pattern(image_file)
        match = pattern.search(md_content)
        if not match:
            return None  # 没找到

        # 3、截取匹配位置的上文和下文（防止索引越界）
        start, end = match.span()
        pre_text = md_content[max(0, start - context_len) : start]
        post_text = md_content[end : min(len(md_content), end + context_len)]

        # 4、返回上下文元组
        return pre_text, post_text

    def _step_3_generate_summaries(
        self, doc_stem: str, target_images: list[tuple[str, str, tuple[str, str]]]
    ) -> dict[str, str]:
        """
        步骤3：批量为待处理图片生成内容摘要,带API速率限制防止触发大模型限流
        :param doc_stem: 文档文件名（不含后缀）,作为大模型prompt上下文
        :param targets: 待处理图片列表,元素为(图片文件名, 图片完整路径, 图片上下文)
        :return: 图片摘要字典,键：图片文件名,值：图片内容摘要
        """

        summaries = {}
        # 2、循环处理图片
        for img_file, image_path, context in target_images:
            # 2.1、速率限制
            with self._rate_lock:
                self._apply_api_rate_limit(self._request_times, max_requests=10)

            # 2.2、调用大模型生成图片摘要
            summaries[img_file] = self._summarize_image(
                image_path, root_folder=doc_stem, image_content=context
            )

        return summaries

    def _apply_api_rate_limit(
        self, request_times: deque[float], max_requests: int, window_seconds: int = 60
    ) -> None:
        """
        通用滑动窗口API速率限制器（抽离为公共工具）
        核心逻辑：维护请求时间戳双端队列,窗口内请求数超上限则自动等待,防止触发第三方API限流
        :param request_times: 存储请求时间戳的双端队列,需外部初始化（全局/单例）,跨调用复用
        :param max_requests: 速率限制窗口内的最大允许请求次数
        :param window_seconds: 速率限制滑动窗口时长,默认60秒（1分钟）
        :return: None,超出限制时会阻塞等待
        """
        current_time = time.monotonic()

        # 1. 清理滑动窗口外的过期请求时间戳,保证队列仅存窗口内的请求
        while request_times and current_time - request_times[0] >= window_seconds:
            request_times.popleft()

        # 2. 窗口内请求数达上限,计算并阻塞等待剩余时间
        if len(request_times) >= max_requests:
            # 计算需要等待的时长（窗口总时长 - 最早请求已存在的时长）
            sleep_duration = window_seconds - (current_time - request_times[0])
            if sleep_duration > 0:
                logging.getLogger().info(
                    f"触发API速率限制,窗口{window_seconds}秒内最多{max_requests}次,需等待：{sleep_duration:.2f} 秒"
                )
                time.sleep(sleep_duration)
                # 等待后更新当前时间,重新清理过期请求（避免等待期间有请求过期）
                current_time = time.monotonic()
                while (
                    request_times and current_time - request_times[0] >= window_seconds
                ):
                    request_times.popleft()

        # 3. 记录当前请求时间戳,加入滑动窗口队列
        request_times.append(current_time)
        logging.getLogger().info(
            f"API请求时间戳已记录,当前{window_seconds}秒窗口内请求数：{len(request_times)}"
        )

    def _summarize_image(
        self, image_path: str, root_folder: str, image_content: tuple[str, str]
    ) -> str:
        """
        调用多模态大模型总结图片内容。

        参数：
        - image_path: 图片本地路径。
        - root_folder: 文档所属文件夹名（提供更多上下文）。
        - image_content: 图片在文档中的上下文 (前文, 后文)。
        """
        try:
            base64_image = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
            chat_model = ChatOpenAI(
                model=lm_config.vl_model,
                api_key=lm_config.api_key,
                base_url=lm_config.base_url,
                temperature=lm_config.llm_temperature,
            )
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"""这是"{root_folder}"文件中的一张图片,图片上文部分为"{image_content[0]}",下文部分为"{image_content[1]}",请用中文简要总结这张图片的内容,用于 Markdown 图片标题。尽量不要超过10个字""",
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{image_mime(image_path)};base64,{base64_image}"
                            },
                        },
                    ],
                }
            ]
            response = chat_model.invoke(messages)
            return response.content.strip().replace("\n", "")

        except Exception as e:  # noqa: BLE001
            self.logger.error(f"图像总结失败：{image_path}, 错误{e}")
            return "图片描述"

    def _step_4_upload_and_replace(
        self,
        client: Minio,
        doc_stem: str,
        target_images: list[tuple[str, str, tuple[str, str]]],
        summaries: dict[str, str],
        md_content: str,
    ) -> tuple[str, set[str]]:
        """先上传带内容版本的图片，返回新正文和保存成功后可删除的旧对象。"""
        bucket = minio_config.bucket_name
        prefix = f"{minio_config.img_dir.rstrip('/')}/{doc_stem}/"
        old = {
            obj.object_name
            for obj in client.list_objects(bucket, prefix=prefix, recursive=False)
            if obj.object_name.startswith(prefix)
            and re.fullmatch(r"[a-f0-9]{64}-[^/]+", obj.object_name[len(prefix):])
            and Path(obj.object_name).suffix.lower() in self.config.image_extensions
        }
        scheme = "https" if getattr(minio_config, "secure", False) else "http"
        info = {}
        for filename, path, _ in target_images:
            # 同名图片内容变化时保留旧版本，避免批次中途失败破坏旧文档。
            with open(path, "rb") as stream:
                digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
                version = digest.hexdigest()
            key = f"{prefix}{version}-{filename}"
            client.fput_object(
                bucket_name=bucket,
                object_name=key,
                file_path=path,
                content_type=image_mime(path),
            )
            old.discard(key)
            url = f"{scheme}://{minio_config.endpoint}/{bucket}/{quote(key)}"
            info[filename] = (summaries[filename], url)

        content = self._process_md_file(md_content, info)
        return content, {key for key in old if quote(key) not in content and key not in content}

    def _remove_obsolete(self, client: Minio, obsolete: set[str]) -> None:
        if not obsolete:
            return
        try:
            errors = client.remove_objects(
                minio_config.bucket_name, [DeleteObject(key) for key in obsolete]
            )
            for error in errors:
                self.logger.error("删除旧图片失败：%s", error)
        except Exception as exc:
            self.logger.warning("旧图片清理失败：%s", exc)

    def _process_md_file(
        self, md_content: str, image_info: dict[str, tuple[str, str]]
    ) -> str:
        """替换本地引用，并统计实际替换次数。"""
        total = 0
        for filename, (summary, url) in image_info.items():
            alt = re.sub(r"([\\\[\]])", r"\\\1", summary)
            md_content, count = self._image_pattern(filename).subn(
                lambda _: f"![{alt}]({url})", md_content
            )
            total += count
        self.logger.info("共替换 %d 处图片引用", total)
        return md_content

    def _step_5_backup_new_md_file(self, origin_md_path: str, md_content: str) -> str:
        """
        步骤5：将处理后的MD内容保存为新文件（原文件不变，避免数据丢失）
        新文件命名规则：原文件名 + _new.md（如test.md → test_new.md）
        :param origin_md_path: 原始MD文件完整路径
        :param md_content: 处理后的新MD内容
        :return: 新MD文件的完整路径
        """
        # 构造新文件路径：替换原后缀为 _new.md
        new_md_file_name = os.path.splitext(origin_md_path)[0] + "_new.md"

        # 同目录临时文件写完后再替换，写入失败保留上一版。
        with NamedTemporaryFile(
            dir=Path(origin_md_path).parent, delete=False
        ) as tmp:
            temp_path = Path(tmp.name)
        try:
            temp_path.write_text(md_content, encoding="utf-8")
            temp_path.replace(new_md_file_name)
        finally:
            temp_path.unlink(missing_ok=True)

        self.logger.info(f"处理后MD文件已保存，新文件路径：{new_md_file_name}")

        return new_md_file_name
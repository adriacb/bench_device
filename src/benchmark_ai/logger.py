from pydantic import BaseModel
import structlog
import logging
from typing import Optional


class LoggerConfig(BaseModel):
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    datefmt: str = "%Y-%m-%d %H:%M:%S"
    handlers: list[structlog.types.Processor] = [
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt=datefmt),
        # default formatter
        structlog.processors.format_exc_info,
        structlog.processors.StackInfoRenderer(),
    ]


class Logger:
    """Application logger wrapper using structlog.

    Configures the standard library logging and structlog once and provides
    named loggers via `get_logger`.
    """

    _configured: bool = False

    def __init__(self, config: Optional[LoggerConfig] = None) -> None:
        self.config = config or LoggerConfig()
        self._configure_once()

    def _configure_once(self) -> None:
        if Logger._configured:
            return

        level_name = (self.config.level or "INFO").upper()
        level = getattr(logging, level_name, logging.INFO)

        # Configure stdlib logging with a ProcessorFormatter so structlog events
        # become proper log records and render correctly.
        shared_pre_chain = [
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.TimeStamper(fmt=self.config.datefmt),
        ]

        processor_formatter = structlog.stdlib.ProcessorFormatter(
            processor=structlog.dev.ConsoleRenderer(colors=True),
            foreign_pre_chain=shared_pre_chain,
        )

        handler = logging.StreamHandler()
        handler.setFormatter(processor_formatter)

        root_logger = logging.getLogger()
        root_logger.handlers.clear()
        root_logger.setLevel(level)
        root_logger.addHandler(handler)

        structlog.configure(
            processors=[
                *shared_pre_chain,
                structlog.stdlib.PositionalArgumentsFormatter(),
                structlog.processors.StackInfoRenderer(),
                structlog.processors.format_exc_info,
                structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
            ],
            logger_factory=structlog.stdlib.LoggerFactory(),
            wrapper_class=structlog.stdlib.BoundLogger,
            cache_logger_on_first_use=True,
        )

        Logger._configured = True

    def get_logger(self, name: Optional[str] = None) -> structlog.stdlib.BoundLogger:
        """Return a structured logger bound to `name`.

        If `name` is None, returns the root structured logger.
        """
        if name:
            return structlog.get_logger(name)
        return structlog.get_logger()


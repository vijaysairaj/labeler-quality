"""Progress logging utilities using tqdm and standard logging.

Provides a light-weight ProgressLogger for CLI and programmatic usage.
"""
from typing import Any, Dict
import logging
from tqdm import tqdm


class ProgressLogger:
    """Lightweight progress logger.

    Args:
        name: Logger name.
        verbose: Whether to enable INFO logs.

    Example:
        >>> logger = ProgressLogger("labeler_quality")
        >>> pbar = logger.start_progress(100, desc="Processing")
        >>> for i in range(100):
        ...     pbar.update(1)
        >>> pbar.close()
    """

    def __init__(self, name: str, verbose: bool = True) -> None:
        self.name = name
        self.verbose = verbose
        self.logger = logging.getLogger(name)
        level = logging.INFO if verbose else logging.WARNING
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        self.logger.setLevel(level)

    def log(self, message: str, level: str = "info") -> None:
        """Log a message.

        Args:
            message: Message text.
            level: One of 'info', 'warning', 'error', 'debug'.
        """
        func = getattr(self.logger, level, self.logger.info)
        func(message)

    def start_progress(self, total: int, desc: str = "") -> tqdm:
        """Start and return a tqdm progress bar."""
        return tqdm(total=total, desc=desc)

    def log_dict(self, data: Dict[str, Any], indent: int = 0) -> None:
        for k, v in data.items():
            self.logger.info("%s: %s", k, v)


def configure_logging(verbose: bool = True) -> None:
    """Configure root logging level."""
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(level=level)

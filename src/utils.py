"""
Utility functions for the activation-extraction pipeline.
"""


def send_notification(message):
    """
    Progress notifications are a no-op in this release.

    The pipeline calls this at the start and end of long runs (and on failures)
    so that a run can report to whatever channel the author is watching. Wire it
    up to yours if you want the same; the scripts print the same information to
    stdout regardless.
    """
    pass

"""Locks that let routes run in worker threads and share one index.

``write_lock`` lets one change happen at a time: loading or syncing the index,
adding or deleting files, saving. It is held during embedding calls, so it can
be held for a long time. Re-entrant, because those steps call each other.

``search_lock`` guards the index in memory. Searches take it, and so does the
short step that applies a change, because a search that runs while entries are
being replaced can fail or see half of a change. Never hold it during a network
call: that would make every query wait.

Take ``write_lock`` first when both are needed. They protect one process only:
several server processes must not share a storage directory.
"""

import threading

write_lock = threading.RLock()
search_lock = threading.Lock()

# Changelog

## Unreleased

### Install

- The README says why a plugin's first start can time out (the first `uvx`
  build and download can pass the client's 30 second limit), that the next
  start works, and two ways to avoid it.
- `bridge install` writes the state folder into the package as
  `NSCR_MCP_HOME`, so a bridge in Houdini registers where the server reads.
- On Windows, a server or `bridge install` started by an MSIX packaged app
  such as a desktop MCP client no longer puts its state, and the package
  copy Houdini imports, under AppData, where Windows redirects them into the
  app's private folder and a Houdini from the Start menu cannot see them. A
  probe file finds the redirection, and the state folder becomes
  `%USERPROFILE%\.nscr-houdini-mcp`, which every other process then uses too.
  `bridge install` and `bridge status` warn when something sits out of sight.

### Skills

- A second skill, `image-to-cops`: recreate a material from a reference image
  as a layered, tileable Copernicus network, bake it to EXR maps, render it on
  the shipped shader ball scene in Karma XPU and compare it with the reference
  on a contact sheet. It ships its own builder library, a bake that streams
  the cook and frees layers as it goes, a memory guard for batches, and notes
  on what makes a procedural material read as real.

### Outputs

- The readable `_run.json` beside each output is now off by default. Set
  `outputs.sidecars = true` in `config.toml` or `.agent/outputs.toml` to
  write it again. The store keeps the same record either way.

### Windows

- Runs against a real Houdini 22 on Windows 11, with GUI sessions and hython
  workers.
- A worker leaves the client's process group when Windows allows it, and
  outlives its server as on macOS and Linux. When Windows does not allow it,
  the worker lives as long as its server, reports `lifetime: server`, and a
  warning says so.
- A worker that reports `lifetime: server` now ends itself when its server
  has gone. Before, it relied on the client's process job to end it, and a
  worker left in a job that outlived the server kept running until its idle
  limit, half an hour by default.
- The server finds Houdini on the system drive when a client starts it
  without `ProgramFiles` set.
- Repeated viewport captures in a worker no longer crash Houdini's Vulkan
  viewport, and the pictures keep their materials.
- A store or registry file that Windows still holds open for a moment is
  tried again briefly, instead of failing or being left behind.

## 0.1.0

The first release: an MCP server for SideFX Houdini 22, the bridge that runs
inside Houdini, and one agent skill.

### The server

- Runs over stdio on Python 3.11 or newer and never imports `hou`. One server
  reaches every Houdini session on the machine, open GUI sessions and headless
  workers alike.
- Eleven tools, in a fixed order so a client can cache the list:
  - `hou_ping`: which session a call reaches, and whether it answers.
  - `hou_sessions`: every session with its state, and starting and stopping
    workers. It never closes a Houdini with a user interface.
  - `hou_scene`: read the scene, open a file, save in place, save the next
    increment, and report what failed to load.
  - `hou_inspect`: nodes, networks and parameters, summary first, paged, and
    without cooking unless asked to.
  - `hou_python`: Python inside a session with the whole `hou` API, with
    namespaces kept between calls, progress notes and cancelling.
  - `hou_jobs`: follow, wait on, cancel and list long running work.
  - `hou_node_type`: what a node type takes, from the running Houdini.
  - `hou_docs`: search and read Houdini's own documentation for the build in use.
  - `hou_compare`: a candidate image beside a reference, as pictures and numbers.
  - `hou_outputs`: managed output paths, the record of what a scene made, and
    a lint of where a scene writes.
  - `hou_capture`: pictures of what a session shows, from one view, four views,
    a turntable or a frame range.
- Errors come back with a code, a message and a hint, and never with a place
  on disk. Large results are written to a file and returned as its path.
- A change sent again under the same operation id is answered from its receipt
  rather than run twice.
- Calls to a Houdini with a user interface are paced so an agent cannot keep
  its interface busy without a break.
- A log in the state folder and on standard error, with one warning for every
  call that ends in an error, naming the tool and the code only.
  `NSCR_MCP_LOG_LEVEL` sets the level.

### The Houdini side

- A bridge on loopback only, with every request and answer signed, one call at
  a time per Houdini, and every call in a GUI session run on its main thread.
- A scene counter that moves whenever the scene is replaced, so a call written
  against a scene that has gone is refused rather than run.
- A pool of hython workers kept warm for heavy work, within a cap.

### The command line

- `bridge install`, `uninstall`, `status` and `snippet` write and check the
  Houdini package, with optional autostart.
- `bridge worker start`, `stop`, `list`, `reserve` and `release` run the pool.
- `skills path` and `skills install` find and copy the shipped skills.
- `config show` and `config init` read and write the server's config file.

### Fixed before release

- `bridge install` from an installed wheel put the environment's whole
  site-packages folder in front of Houdini's `PYTHONPATH`, so numpy built for
  another Python, and every other library there, loaded in place of Houdini's
  own and broke Houdini's own tools on start. Houdini is now given a folder
  holding this package alone: `src/` in a checkout, and otherwise a copy made
  under the state folder, which Houdini's path takes the startup files from
  too. Copies are named after what they hold and never change, old ones go a
  week after they were last used, and uninstall removes them. Workers the
  pool starts, and `bridge snippet`, get the same.
- A bridge reports the version it runs, and `hou_ping`, `hou_sessions` and
  `bridge status` say when it is not the server's.

### The skill

- `houdini-artist`: how an agent plans, builds, checks its work against a
  reference and hands a scene on, with a block of house conventions to edit.

### Known limits

- A coordination store held by another process can stall a call in a GUI
  session, and Houdini's interface with it, for up to the store's busy
  timeout of ten seconds.

### Tested on

- macOS on Apple silicon with Houdini 22.0.368 and 22.0.429.
- Windows and Linux run the unit tests in CI only, not yet against a real
  Houdini.

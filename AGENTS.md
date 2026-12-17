# Repository Collaboration Rules

## Software Development and User Collaboration

- Record only general rules in this file. Keep case-specific rules out of this file.
- Keep design rules for library tools, algorithms, and software behavior in this section, even when they affect scene data or rendered images. Reserve Scene Design for rules about the content and appearance of individual scenes.
- For questions or investigation requests, inspect and report your findings. Changes to files, code, or project state require an explicit user request.
- If a requested change would make the code or documentation worse and appears to rest on a mistaken premise, explain the premise, the relevant evidence, and the expected impact. Ask the user to confirm before making the change.
- Interpret a question about a scene's resolution as asking for the model's resolution. Answer only with the model's resolution.
- When the user asks to open an interactive window to inspect a model, use this project's interactive renderer window.
- When the user asks to add a feature, parameter, keyboard shortcut, or anything else, first check the repository for an identical or similar implementation. If one exists, tell the user where to find it, how to use it, and how it differs from the request. Avoid adding duplicates.
- By default, do not add or retain compatibility paths for old data or old usage. If you believe a compatibility path is necessary, explain why and obtain the user's explicit approval before adding or retaining it.
- Skip smoke tests by default.
- Use the quickest test that can answer the question. When multiple cases exercise materially similar behavior, test one representative case unless the user explicitly requests broader coverage.
- For any low-risk operation, skip separate verification by default. Stop when the operation result confirms completion. If completion is unclear, use the quickest targeted check that can confirm it. For example, check the destination listing after organizing files, review the edited text after changing documentation, or confirm that video assembly succeeded and produced the output. Investigate specific failures or discrepancies as needed, and perform additional verification when the user explicitly requests it.
- When optimizing performance, benchmark the smallest complete workflow that contains every stage being optimized. Keep the workload, input, and output requirements fixed across comparisons, and exclude unrelated work from the benchmark.
- When refactoring, avoid indirect or inefficient implementations whose sole purpose is to reproduce the previous implementation's floating-point rounding.
- Use placeholder paths in all command examples in the repository. Omit actual filenames of local test scenes.
- Keep Markdown prose on one source line per paragraph. Insert line breaks only when they carry meaning, and let the Markdown renderer handle visual wrapping.
- Create Git branches or worktrees only when the user explicitly requests their creation.
- Allow a dependency between code files only when it is warranted by both their responsibilities and the repository's file structure.
- Before implementing a feature, identify which component owns each data type and operation, and check that dependencies point toward the component that owns them. Keep logically and semantically independent concerns independently usable. For example, file codecs should translate scene data at the I/O boundary, and in-memory drawing and editing should remain independent of file formats.
- A sparse scene contains content in many small local regions separated by empty regions that can be several orders of magnitude larger.
- Use a dense temporary table for drawing only when the geometry densely occupies the table's region. A tight local bounding box can qualify for a solid sphere or a line segment. A point cloud can remain sparse inside its own bounding box, so organize its drawing data by the voxels or bricks the points actually hit.
- Library drawing and voxel editing operations must not automatically merge bricks into uniform bricks unless the operation itself fills a region with a constant value.
- If performance considerations justify coupling otherwise independent concerns, report the coupling to the user before implementation. Explain which components become dependent, why the independent design is insufficient, the expected performance benefit, and what flexibility the coupling costs.
- Name Python entry scripts for the action they perform. Subdirectory entry points may use a descriptive filename or use `__main__.py` when package-level execution is useful.
- Extend the canonical implementation through the existing code path. Always report any proposed parallel workflow, implementation, or fork to the user before building it. This applies to every task and component, including experiments, subclasses, and scripts inside or outside the repository. Explain what would run in parallel, why the existing path is insufficient, and the substantial reason for the change. Obtain the user's explicit approval before implementing it.
- Keep parallel implementations, workflows, and approaches independent of one another. Each alternative must be usable without importing, calling, or otherwise relying on another alternative. Shared functionality may live in a separate component that is independent of every alternative.
- Explicitly report every change to a rendering algorithm, including work in experiments outside the repository. Before implementation, explain the current behavior, the proposed algorithmic change, why it is needed, and its expected impact on rendering. In the final report, state what changed and how it was verified.
- Before implementing any substantial change that the user's wording does not explicitly include, report it separately and obtain explicit confirmation. This applies even when you judge the change to be an inevitable consequence of the request. Describe the change, why you believe it is required, and its expected effects.
- If a dependency, file, repository, tool, or entry point needed for the requested workflow is missing or cannot be located, tell the user explicitly what is missing and which step it blocks before proceeding with any fallback. Label any fallback result clearly and state which requested step still needs to be completed or verified.
- Run `git commit`, `git commit --amend`, or `git push` only when the user explicitly requests that specific operation.
- Write commit subjects as `<type>: <summary>`. Use a lowercase type that matches the change, such as `feat`, `docs`, `perf`, `chore`, or `fix`. Summarize the main change so readers can tell what the commit does. Omit unchanged behavior and capabilities, including existing functionality used by the change.
- Whenever the user asks for a commit, include any current changes to `AGENTS.md` in that same commit.
- Use the project defaults unless the user requests a different value or there is a concrete reason to override a default. State the reason when you choose an override.
- Save output images as JPEG at 80% quality by default unless the user requests a different format or quality.
- When the user asks for a visualization, export a scene file (such as VXB) only if the user explicitly requests a scene file.
- Use the most straightforward implementation for every change. If a requested change needs a more complex design, explain the design and why the straightforward approach is insufficient, then obtain the user's explicit confirmation before implementing it.
- Fix renderer defects in the renderer. Keep the original scene data and settings as the reference when diagnosing or verifying a renderer fix. Do not change geometry, materials, lighting, or other scene inputs to conceal a renderer defect.
- When transferring a generated scene through files, keep all scene data required by the renderer in one scene file. Do not supplement that file through sidecar files, imported scene-generation code, or other channels. The renderer may also consume a generated scene directly from memory, including GPU-resident data, without a scene file. Rendering settings, lights, and special material attributes may be supplied directly at render time, with a combined maximum of 30 scalar values (floats, integers, or booleans). Count each component of a vector, matrix, or collection separately, and use these settings only for their stated purpose.

## Scene Design

- Use sparse scenes by default for new scenes. Make an exception when there is a specific reason or the user requests one.
- When the user asks for random samples, draw each sample independently from the full specified or chosen distribution. If the user does not specify a distribution, choose and state the distribution and its sampling domain. Sample by perturbing an existing example, parameter set, or reference only when the user explicitly requests sampling near it. Do not use stratification, quotas, or forced parameter-space coverage unless the user explicitly requests it, because these change the sample distribution the user sees.
- When designing any scene, use material emission only for objects that emit light in reality.
- When designing scenes, omit uniform ambient light by default or keep it very weak.
- When designing new scenes, consider uniform bricks only for regions hidden beneath multiple layers of opaque voxels or for large smoke volumes where lighting is expected to vary gradually.

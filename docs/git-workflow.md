# Git workflow

## Branches

- `main` is the stable integration branch. Do not develop directly on it.
- Frontend work uses `feat/frontend-*` branches.
- Backend work uses `feat/backend-*` branches.
- Shared API changes use `contract/*` branches and require both frontend and
  backend review.

## Worktrees

Keep the frontend checkout in the repository root. Backend development can run
from a separate worktree:

```bash
git worktree add ../FusionPDF-backend feat/backend/bootstrap
```

Each person should commit only the files they own. A backend change starts
inside `backend/`; API contract changes are made in `contracts/openapi.yaml`
first, then consumed by both sides.

## Integration

Keep branches short-lived. Rebase or merge `main` frequently, open a pull
request, and merge only after the relevant checks pass.

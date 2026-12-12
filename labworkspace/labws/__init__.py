"""labws 包: 基于 h5py 的本地实验记录工作区。"""

from .core import (
    View,
    WorkspaceError,
    WorkspaceLocked,
    Writer,
    create_workspace,
    list_snapshots,
    open_view,
    read_version,
    release_snapshot,
    save_snapshot,
    workspace_size,
)
from .branch import (
    Branch,
    BranchError,
    BranchNotFound,
    BranchSealed,
    BranchView,
    Conflict,
    ConflictRow,
    ConflictSide,
    DecisionMap,
    MergeResult,
    ReviewError,
    ReviewIncomplete,
    ReviewItem,
    ReviewOrder,
    ReviewStale,
    ReviewStatus,
    SIDE_BRANCH,
    SIDE_MAIN,
    create_branch,
    create_review,
    get_review,
    list_branches,
    list_reviews,
    open_branch,
    open_branch_view,
    open_review,
    confirm_review,
    resolve_review,
    submit_review,
)

# 语义别名, 便于按不同命名习惯调用。
Review = ReviewOrder
ReviewTicket = ReviewOrder
MergeOrder = ReviewOrder
Ticket = ReviewOrder
Order = ReviewOrder
TrialBranch = Branch
BranchHandle = Branch
create_trial_branch = create_branch
new_branch = create_branch
open_trial_branch = open_branch
open_trial_view = open_branch_view
get_review_order = get_review
list_review_orders = list_reviews
fetch_review = get_review
issue_review = submit_review
merge_review = confirm_review
approve_review = confirm_review

__all__ = [
    # 主线核心
    "View",
    "WorkspaceError",
    "WorkspaceLocked",
    "Writer",
    "create_workspace",
    "open_view",
    "read_version",
    "save_snapshot",
    "release_snapshot",
    "list_snapshots",
    "workspace_size",
    # 分支 / 会审
    "Branch",
    "BranchView",
    "BranchError",
    "BranchNotFound",
    "BranchSealed",
    "ReviewOrder",
    "ReviewItem",
    "Conflict",
    "ConflictRow",
    "Review",
    "ReviewTicket",
    "MergeOrder",
    "Ticket",
    "Order",
    "ReviewError",
    "ReviewIncomplete",
    "ReviewStale",
    "ReviewStatus",
    "ConflictSide",
    "DecisionMap",
    "MergeResult",
    "SIDE_MAIN",
    "SIDE_BRANCH",
    "TrialBranch",
    "BranchHandle",
    "create_branch",
    "create_trial_branch",
    "new_branch",
    "open_branch",
    "open_trial_branch",
    "open_branch_view",
    "open_trial_view",
    "list_branches",
    "submit_review",
    "create_review",
    "issue_review",
    "resolve_review",
    "confirm_review",
    "merge_review",
    "approve_review",
    "get_review",
    "open_review",
    "get_review_order",
    "list_reviews",
    "list_review_orders",
]

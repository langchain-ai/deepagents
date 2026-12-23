"""Restyle only what depends on terminal focus when the terminal gains or loses it.

Textual marks the `App` node `:focus` or `:blur` as the terminal window gains
or loses focus, then re-applies the stylesheet to every node on the active
screen. Nothing else about the DOM changed at that point, so a node's styles
can only differ if a rule tests that pseudo-class on the `App` node, as
Textual's own `App:blur HeaderTitle` does. This module finds those rules in
the live stylesheet and restyles only the nodes they can target, so the cost
no longer grows with the transcript.

The analysis reads the parsed stylesheet on every focus change and never names
a specific rule. It answers "cannot tell" for any rule form that it does not
cover, and the caller then runs Textual's full restyle.

It reads Textual's private `DOMNode._selector_names` and
`DOMNode._get_component_classes`, which are the keys `Stylesheet.apply` itself
uses to pick the rules for a node. Validated against Textual 8.2.8.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING

from textual.css.model import CombinatorType
from textual.widget import Widget

if TYPE_CHECKING:
    from textual.app import App
    from textual.css.model import RuleSet, Selector
    from textual.dom import DOMNode
    from textual.screen import Screen

logger = logging.getLogger(__name__)

_APP_FOCUS_PSEUDO_CLASSES = frozenset({"focus", "blur"})
"""Pseudo-classes that follow terminal focus when a selector names the `App`."""

_KNOWN_PSEUDO_CLASSES = frozenset(
    {
        "ansi",
        "blur",
        "can-focus",
        "dark",
        "disabled",
        "empty",
        "enabled",
        "even",
        "first-child",
        "first-of-type",
        "focus",
        "focus-within",
        "hover",
        "inline",
        "last-child",
        "last-of-type",
        "light",
        "nocolor",
        "odd",
    }
)
"""Every pseudo-class of Textual 8.2.8.

Of these, only `focus` and `blur` on the `App` node read terminal focus. A
later Textual could add one that also does, so a stylesheet that uses a name
outside this set gets the full restyle.
"""

_KNOWN_COMBINATORS = frozenset(
    {CombinatorType.SAME, CombinatorType.DESCENDENT, CombinatorType.CHILD}
)
"""Combinators for which the first compound alone can match the `App` node."""

_UNIVERSAL = "*"
"""Name under which Textual indexes a rule that can apply to any node."""


@cache
def _warn_internals_moved(reason: str) -> None:
    """Log, once for each `reason`, that the restyle can no longer be narrowed.

    Args:
        reason: The error raised by the Textual internal that moved.
    """
    logger.warning(
        "Terminal focus restyles every node again; Textual internals moved: %s",
        reason,
    )


def _first_compound(selectors: list[Selector]) -> list[Selector]:
    """Return the leading selectors that are all matched against one node.

    Args:
        selectors: A selector chain, such as the three selectors of
            `App.-dark-mode:blur HeaderTitle`.

    Returns:
        The first selector and those joined to it without a combinator.
    """
    end = 1
    while end < len(selectors) and selectors[end].combinator is CombinatorType.SAME:
        end += 1
    return selectors[:end]


def _tests_app_focus(selectors: list[Selector], app: App) -> bool:
    """Whether a selector chain matches differently when `app` changes focus.

    The compounds of a chain match successively deeper nodes on the path from
    the `App` to the styled node, and the last compound matches the styled node
    itself. The `App` is never restyled here, so only the first compound of a
    chain with at least two can be matched against it.

    Args:
        selectors: A selector chain from the stylesheet.
        app: The running app.

    Returns:
        `True` when the first compound tests `:focus` or `:blur` and, pseudo-
            classes aside, names `app`.
    """
    compound = _first_compound(selectors)
    if len(compound) == len(selectors):
        return False
    if all(
        selector.pseudo_classes.isdisjoint(_APP_FOCUS_PSEUDO_CLASSES)
        for selector in compound
    ):
        return False
    return all(
        replace(selector, pseudo_classes=set()).check(app) for selector in compound
    )


def _rule_tests_app_focus(rule: RuleSet, app: App) -> bool | None:
    """Whether a rule matches differently when `app` changes focus.

    Args:
        rule: A rule from the stylesheet.
        app: The running app.

    Returns:
        `None` when the rule has a form this analysis does not cover.
    """
    if not rule.pseudo_classes <= _KNOWN_PSEUDO_CLASSES:
        return None
    if rule.pseudo_classes.isdisjoint(_APP_FOCUS_PSEUDO_CLASSES):
        return False
    chains = [selector_set.selectors for selector_set in rule.selector_set]
    if any(
        selector.combinator not in _KNOWN_COMBINATORS
        for chain in chains
        for selector in chain
    ):
        return None
    return any(_tests_app_focus(chain, app) for chain in chains)


def _app_focus_selector_names(app: App) -> set[str] | None:
    """Collect the selector names of the rules that test the focus of `app`.

    Args:
        app: The running app.

    Returns:
        The names under which Textual indexes those rules, in the format of
            `RuleSet.selector_names`. `None` when the affected nodes cannot be
            narrowed down: a rule has a form the analysis does not cover, or
            one can apply to any node.
    """
    names: set[str] = set()
    for rule in app.stylesheet.rules:
        tests_focus = _rule_tests_app_focus(rule, app)
        if tests_focus is None:
            return None
        if tests_focus:
            names |= rule.selector_names
    return None if _UNIVERSAL in names else names


def _shown_scrollbars(node: DOMNode) -> list[DOMNode]:
    """Return the scrollbars that Textual styles along with `node`.

    Scrollbars are not children of the widget they belong to. A restyle reaches
    them only through that widget.

    Args:
        node: A node on the screen.

    Returns:
        The scrollbars `node` shows, and the corner between them.
    """
    if not isinstance(node, Widget):
        return []
    vertical = node.show_vertical_scrollbar
    horizontal = node.show_horizontal_scrollbar
    if not ((vertical or horizontal) and node.is_scrollable):
        return []
    scrollbars: list[DOMNode] = []
    if vertical:
        scrollbars.append(node.vertical_scrollbar)
    if horizontal:
        scrollbars.append(node.horizontal_scrollbar)
    if vertical and horizontal:
        scrollbars.append(node.scrollbar_corner)
    return scrollbars


def _carries(names: set[str], component_classes: set[str], node: DOMNode) -> bool:
    """Whether Textual looks up a rule under one of `names` to style `node`.

    Styling a node also styles one virtual node for each of its component
    classes, which a rule reaches through the class name.

    Args:
        names: Selector names from `_app_focus_selector_names`.
        component_classes: The class names among `names`, without the dot.
        node: A node on the screen, or a scrollbar.

    Returns:
        `True` when `node` or one of its component classes has such a name.
    """
    if not names.isdisjoint(node._selector_names):
        return True
    return bool(component_classes) and not component_classes.isdisjoint(
        node._get_component_classes()
    )


def _can_apply(names: set[str], component_classes: set[str], node: DOMNode) -> bool:
    """Whether a rule indexed under one of `names` can apply when `node` is styled.

    Args:
        names: Selector names from `_app_focus_selector_names`.
        component_classes: The class names among `names`, without the dot.
        node: A node on the screen.

    Returns:
        `True` when `node` or a scrollbar it shows carries one of the names.
    """
    return _carries(names, component_classes, node) or any(
        _carries(names, component_classes, scrollbar)
        for scrollbar in _shown_scrollbars(node)
    )


def _focus_dependent_nodes(app: App, screen: Screen) -> list[DOMNode] | None:
    """Find the nodes on `screen` whose styles can depend on the focus of `app`.

    Args:
        app: The running app.
        screen: The screen being restyled.

    Returns:
        The nodes to restyle, or `None` when they cannot be narrowed down.
    """
    names = _app_focus_selector_names(app)
    if names is None:
        return None
    if not names:
        return []
    component_classes = {name[1:] for name in names if name.startswith(".")}
    return [
        node
        for node in screen.walk_children(with_self=True)
        if _can_apply(names, component_classes, node)
    ]


def restyle_for_app_focus(app: App, screen: Screen, *, animate: bool) -> bool:
    """Apply a change of terminal focus to the styles of `screen`.

    Args:
        app: The running app, whose `:focus`/`:blur` state just changed.
        screen: The screen that Textual is about to restyle in full.
        animate: Whether to animate the changed styles, as the full restyle
            would.

    Returns:
        `True` when every node that can depend on the focus of `app` was
            restyled. `False` when nothing was done and the caller must run
            the full restyle: a rule has a form the analysis does not cover,
            or the Textual internals it reads have moved.
    """
    try:
        nodes = _focus_dependent_nodes(app, screen)
    except (AttributeError, TypeError) as exc:
        _warn_internals_moved(repr(exc))
        return False
    if nodes is None:
        return False
    if nodes:
        app.stylesheet.update_nodes(nodes, animate=animate)
    return True

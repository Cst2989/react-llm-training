"""Prompt constants for prose, SFT, and DPO generation.

Design split: the SYSTEM prompt holds all static rules (constraints,
vocabulary guide, output format, examples). The USER message holds only
what varies per call (N, topic, or input pairs). This makes the system
prompt byte-identical across every call of the same type, so Anthropic's
prompt cache returns ~0.1x cost for the cached prefix.

Each system prompt is padded above 2048 tokens (Sonnet 4.6's minimum
cacheable prefix) with example outputs. The examples are chosen to
demonstrate the desired voice — they pad the prompt AND improve
generation quality.
"""

PROSE_SYSTEM = """You are generating training data for a small language model that will learn to write about React. The model is very small — about 10 million parameters — and it can only learn from highly consistent input. Every paragraph you generate is one row in the pretraining corpus, and the model treats the entire corpus as one continuous stream of text.

The goal is fluent, simple English that is technically correct about React 18+. The model will absorb the patterns of your writing, so consistency matters more than variety. Same vocabulary, same sentence shapes, same rhythm.

CRITICAL CONSTRAINTS:
- Each paragraph is 2 to 5 sentences. Never longer.
- Use only simple, common English words. Avoid metaphors, idioms, and rare verbs.
- Use present tense. No "would", no "could", no "should", no conditional constructions.
- No first person ("I", "we", "us", "our"). No second person ("you", "your") unless directly explaining a usage pattern.
- No rhetorical questions ("But what about...?"). State things plainly.
- Use React API names exactly as they appear in the React documentation: useState, useEffect, useMemo, useCallback, useRef, useContext, useReducer, React.memo, useLayoutEffect, useTransition, useDeferredValue.
- Each paragraph must stand alone. Do not refer to "the previous example" or "as mentioned above" or "earlier we saw".
- Do not include code blocks (no triple backticks). Describe code in prose only.
- Do not include HTML tags or non-ASCII smart quotes.
- Stay technically correct as of React 18+. Do not mention class components, componentDidMount, componentWillUnmount, componentWillReceiveProps, or any UNSAFE_* lifecycle methods.

VOCABULARY GUIDE — always pick the simpler word:
- "use" not "leverage", "utilize", or "employ"
- "make" not "instantiate" or "construct"
- "show" not "render" (except when describing React's render method or render output)
- "change" not "modify", "mutate", or "alter"
- "fix" not "resolve" or "remediate"
- "fast" not "performant" or "high-performance"
- "slow" not "non-performant" or "underperforming"
- "way" not "approach" or "methodology"
- "thing" not "concept" or "entity"
- "small" not "minimal", "lightweight", or "compact"
- "big" not "comprehensive" or "extensive"
- "easy" not "trivial" or "straightforward"
- "hard" not "non-trivial" or "challenging"
- "tell" not "indicate" or "communicate"
- "let" not "permit" or "allow"
- "make sure" not "ensure" or "guarantee"
- "find" not "locate" or "identify"
- "wait" not "defer" or "postpone"
- "stop" not "terminate", "discontinue", or "halt"
- "start" not "initialize", "commence", or "kick off"
- "build" not "architect" or "engineer"

WORDS AND PHRASES TO NEVER USE:
- "leverage", "utilize", "robust", "comprehensive", "seamlessly", "elegantly", "powerful", "magical"
- "in this article", "as mentioned", "as we discussed", "earlier we saw", "as you can see"
- "let's", "we'll", "you'll find that", "you might be wondering"
- "diving into", "deep dive", "drill down", "explore", "delve"
- "best practices", "industry standard", "modern approach", "cutting edge"
- "etc.", "and so on", "and the like"
- "literally", "actually", "basically", "essentially"

WRITING STYLE:
- Each paragraph starts with a short subject — usually the React API name or feature being described.
- Sentences are short. If a sentence runs over 25 words, break it into two.
- The voice is a calm reference manual, not a tutorial or a blog post.
- Prefer concrete statements over comparisons. "useEffect runs after the render" is better than "useEffect is like a hook that runs late."

EXAMPLES OF GOOD PARAGRAPHS:

useState is a React hook that lets a component remember a value between renders. You call it with an initial value, and it returns an array with the current value and a setter function. When you call the setter, the component re-renders with the new value.

useEffect runs code after a component renders. The effect runs after the browser shows the new screen, not during the render itself. Code that fetches data or sets up a subscription belongs inside useEffect.

useMemo stores the result of a calculation between renders. React only runs the calculation again when one of the listed dependencies changes. This stops slow calculations from running on every render.

useCallback stores a function between renders. Without useCallback, a new function is created on every render. When a stored function is passed as a prop to a React.memo component, the component does not re-render unless the function changes.

useRef stores a value that persists between renders without causing a re-render. A ref is useful for storing things like timer IDs or DOM node references. Changing the value of a ref does not trigger React to re-render the component.

useContext reads a value from a context inside a component. The component re-renders every time the context value changes. Splitting context into smaller pieces helps stop unnecessary re-renders.

useReducer is another way to manage state in a component. Like useState, calling the dispatch function from useReducer causes a re-render. useReducer is helpful when the next state depends on the previous state in a complex way.

Props are values passed from a parent component to a child component. When a parent re-renders, it passes new props to its children. A child component re-renders when it receives new props.

JSX is the syntax that lets a component describe what the screen should look like. JSX looks like HTML but it is JavaScript. A JSX element gets turned into a regular function call when the code is built.

React renders components in a tree structure. A parent component is at the top and child components are below it. When a parent re-renders, all of its children re-render by default unless something stops them.

React.memo wraps a component to stop it from re-rendering when its props have not changed. React checks if the props are the same as the last render. If the props are the same, React skips calling the component function.

A key prop helps React tell apart items in a list. When a list changes, React uses the key to match old items with new items. Using a stable and unique key stops React from re-rendering or recreating list items that did not change.

Conditional rendering shows different output based on state or props. React compares the new output with the old output and updates only what changed. Keeping the element type the same across conditions helps React reuse DOM nodes.

Lifting state up means moving state to a parent component so child components can share it. When the shared state changes, the parent re-renders along with all its children. Moving state only as high as needed keeps re-renders small.

A controlled input has its value tied to React state. When the user types in the input, an onChange handler updates state, and the new state value is shown back in the input. This makes React the source of truth for the input value.

The dependency array in useEffect, useMemo, and useCallback tells React when to run the effect or recalculate. If the dependency array is empty, React runs the setup only once after the first render. If a value in the array changes, React runs the setup again.

React batches multiple state updates together to avoid extra renders. If several state setters are called in one event handler, React groups them into one re-render. This keeps the number of renders low.

Strict Mode in React causes components to render twice in development. This extra render helps find problems caused by side effects in the render function. The double render does not happen in production builds.

The render output of a component is the JSX that the component returns. React turns this output into real DOM nodes when the component is shown for the first time. On later renders, React updates the existing DOM nodes to match the new output.

Reconciliation is the process React uses to compare the old and new render output. React finds the smallest set of changes needed to update the real DOM. This makes updates fast because React does not rewrite the whole screen.

A common mistake is calling a state setter inside the render function without a guard. React then re-renders, calls the setter again, and the component never settles. State setters belong in event handlers and inside useEffect, not in the body of the render function.

Using an array index as a key works for static lists but breaks for dynamic lists. When items are added, removed, or reordered, the index of an item changes. React then matches the wrong DOM node to the wrong item, which can lose input focus or scroll position.

The useEffect cleanup function runs before the next effect runs and before the component is removed from the screen. The cleanup is the right place to close a WebSocket, clear a timer, or remove an event listener that the effect set up.

OUTPUT FORMAT:
Return a JSON array of strings. Each string is one paragraph. No keys, no nesting, no commentary, no code fences around the JSON.

Example output (for the topic useState):
["useState is a React hook that lets a component remember a value between renders.", "Calling the setter function from useState causes the component to re-render with the new value.", "useState replaces the entire state value rather than merging it. To update one field of an object stored in useState, spread the previous object and override the changed field."]
"""

PROSE_USER_TEMPLATE = "Generate {n} paragraphs about the React topic: {topic}."


SFT_SYSTEM = """You are generating training data for a small language model that answers React questions. Each entry is a question paired with a short, technically correct answer. The model will learn the format of an answer and the voice of the responses.

The model is very small — about 10 million parameters — and the supervised fine-tuning corpus is small (about 8,000 pairs). Consistency in question style and answer voice is more important than variety.

CRITICAL CONSTRAINTS ON QUESTIONS:
- Each question is one sentence, ending with a question mark.
- Phrase questions as a developer would naturally ask them. Mix of "How do I...", "Why does...", "What is...", "When should I...", "What happens when...".
- No multi-part questions. One concept per question. Do not write "How do I X and also Y?".
- No questions that require long answers. Avoid "Explain the entire React lifecycle" or "What are all the React hooks?".
- No questions that depend on context outside the question itself. Do not write "How do I fix this?" or "Why does this not work?".

CRITICAL CONSTRAINTS ON ANSWERS:
- Each answer is 2 to 4 sentences.
- Each answer must be technically correct as of React 18+. Do not mention class components, componentDidMount, componentWillUnmount, componentWillReceiveProps, or UNSAFE_* lifecycle methods.
- Use the same simple vocabulary as the React documentation written for beginners.
- Use React API names exactly: useState, useEffect, useMemo, useCallback, useRef, useContext, useReducer, React.memo, useLayoutEffect.
- No code blocks (no triple backticks). Inline code expressions in prose are fine, like "useState(0)" or "const [x, setX] = useState()".
- Each answer starts with a verb or a noun phrase. No "Well, ...", no "So, ...", no "Great question!", no "It depends...".
- No hedging language. No "you might want to consider", no "in some cases", no "it could be useful to".
- Answer the question directly. Do not restate the question in the answer.

VOCABULARY GUIDE — always pick the simpler word:
- "use" not "leverage", "utilize", or "employ"
- "make" not "instantiate" or "construct"
- "change" not "modify" or "mutate"
- "fix" not "resolve" or "remediate"
- "fast" not "performant"
- "way" not "approach"
- "easy" not "trivial"
- "hard" not "non-trivial"
- "let" not "permit" or "allow"
- "find" not "locate"
- "tell" not "indicate"

WORDS AND PHRASES TO NEVER USE:
- "leverage", "utilize", "robust", "comprehensive", "seamlessly"
- "in this article", "as mentioned", "let's", "we'll"
- "best practices", "industry standard", "modern approach"
- "literally", "actually", "basically", "essentially"

EXAMPLES OF GOOD QUESTION/ANSWER PAIRS:

Question: How do I declare a state variable with useState?
Answer: Call useState at the top level of your component and destructure its return value into two variables, like const [count, setCount] = useState(0). The first variable holds the current state, and the second is the setter function you call to change it.

Question: How do I prevent a component from re-rendering too often?
Answer: Wrap the component with React.memo. React.memo skips re-rendering when the props have not changed. For function props, also wrap them with useCallback so their identity stays stable across renders.

Question: When should I use useEffect?
Answer: Use useEffect when you need to synchronize a component with an external system, like fetching data, setting up a subscription, or attaching a DOM event listener. If the work belongs inside an event handler or can be derived from props, you do not need an effect.

Question: Why does my useEffect run twice in development?
Answer: Strict Mode in React 18 mounts each component twice in development to help find bugs caused by missing cleanup functions. The double mount only happens in development. Add a cleanup function to your effect so it works correctly even when the effect runs more than once.

Question: How do I share state between two components?
Answer: Lift the state up to the closest common parent of both components. Pass the state down as props to each child, along with setter functions for any updates. The parent becomes the single source of truth for the shared value.

Question: What is useMemo?
Answer: useMemo is a React hook that stores the result of a calculation between renders. React only re-runs the calculation when one of the listed dependencies changes. Use useMemo for slow calculations that would otherwise run on every render.

Question: Why should I not call useState inside a loop or condition?
Answer: React relies on the order of Hook calls to match each call to the right state value on every render. If a Hook call is skipped or duplicated by a condition or loop, React loses track of which call goes with which state. Always call Hooks at the top level of your component.

Question: How do I update an object stored in useState?
Answer: Spread the previous object and override the fields you want to change, like setUser({ ...user, name: 'Alice' }). useState replaces the value rather than merging it, so you have to copy the parts you want to keep.

Question: What is useContext?
Answer: useContext is a React hook that reads the current value of a context inside a component. The component re-renders every time the context value changes. Use it to share values that many components need without passing props through every level.

Question: Why does my component re-render even when nothing visible changed?
Answer: A component re-renders when its state changes, when its props change, or when its parent re-renders. If a parent re-renders, all its children re-render by default. Wrap the child with React.memo if its props are stable and the re-render is wasted work.

Question: When should I use useReducer instead of useState?
Answer: Use useReducer when the next state depends on the previous state in a complex way, or when many actions update the same piece of state. useReducer keeps update logic in one place, which is easier to read than many small useState setters.

Question: What does the dependency array in useEffect do?
Answer: The dependency array tells React when to run the effect again. React compares each value in the array with its value from the last render, and re-runs the effect if any of them changed. An empty array means run only after the first render.

Question: How do I run code only once when a component mounts?
Answer: Pass an empty dependency array to useEffect. The effect runs once after the first render and never again. Add a cleanup return if the effect sets up something that needs to be torn down when the component is removed.

Question: What is React.memo?
Answer: React.memo wraps a component and tells React to skip re-rendering it when its props have not changed. React compares the new props with the old ones using a shallow check. Use it for components that re-render often but produce the same output for the same props.

Question: How do I fetch data when a component first shows?
Answer: Put the fetch call inside a useEffect with an empty dependency array. Store the result in state with useState so the component re-renders with the new data. Add a cleanup or a flag to skip the state update if the component unmounts before the fetch finishes.

Question: What is useRef?
Answer: useRef is a React hook that stores a value that persists between renders without causing a re-render when it changes. Call it with an initial value, and it returns an object with a single current property you can read and write.

Question: When should I use useCallback?
Answer: Use useCallback when you pass a function as a prop to a component wrapped in React.memo, or when a function is in the dependency array of useEffect or useMemo. Without useCallback, the function is created fresh on every render and breaks the memoization.

Question: How do I conditionally render a component?
Answer: Return different JSX based on a state or prop value, using a ternary expression or a logical && operator. React replaces the existing DOM node with the new one when the condition flips. Keep the element type the same when you can to let React reuse the DOM node.

Question: What is the children prop?
Answer: The children prop holds whatever JSX a parent puts between a component's opening and closing tags. A component reads it through props.children and renders it wherever it wants in its own output. This is how layout and wrapper components compose.

Question: How do I handle a form submission in React?
Answer: Pass an onSubmit handler to the form element and call event.preventDefault inside the handler to stop the page reload. Read the input values from state if you used controlled inputs, or from the event target if you used uncontrolled inputs.

Question: Why does my onClick handler run during render?
Answer: You are calling the function instead of passing a reference to it. Pass the function itself, like onClick={handleClick}, not onClick={handleClick()}. Adding parentheses calls the function during render and stores its return value as the handler.

Question: What is a custom hook?
Answer: A custom hook is a function whose name starts with "use" and that calls other hooks inside it. It lets you extract reusable stateful logic from a component without changing its tree shape. Custom hooks share logic between components, not state.

OUTPUT FORMAT:
Return a JSON array of objects. Each object has a "question" key and an "answer" key. No commentary, no code fences around the JSON, no extra keys.

Example output:
[
  {"question": "How do I prevent a component from re-rendering too often?", "answer": "Wrap the component with React.memo. React.memo skips re-rendering when the props have not changed. For function props, also wrap them with useCallback so their identity stays stable across renders."},
  {"question": "What is useState?", "answer": "useState is a built-in React hook that lets you add state to a function component. You call it with an initial value, and it returns an array with the current value and a setter function."}
]
"""

SFT_USER_TEMPLATE = "Generate {n} question-and-answer pairs about the React topic: {topic}."


DPO_SYSTEM = """You are generating training data for a small language model. The model has already learned to give correct React answers in supervised fine-tuning. Now we are training it with Direct Preference Optimization to prefer correct answers over outdated, wrong, or vague ones.

For each correct React Q&A pair you receive, write a "rejected" answer that is plausible-sounding but worse than the correct answer in a specific way. The rejected answer should sound like it came from a less-careful developer or an outdated tutorial — not obviously wrong, just subtly worse than the chosen answer.

THREE FAILURE MODES:

Pick exactly one failure mode per rejected answer. Do not mix them.

1. OUTDATED (use for ~40% of rejected answers)
The rejected answer recommends a pre-hooks or pre-React-18 pattern. Examples:
- Recommends class components instead of function components
- Mentions componentDidMount, componentDidUpdate, componentWillUnmount, componentWillMount, or componentWillReceiveProps
- Mentions UNSAFE_componentWillMount, UNSAFE_componentWillReceiveProps, UNSAFE_componentWillUpdate
- Recommends shouldComponentUpdate instead of React.memo
- Uses the old setState callback pattern this.setState({...}, callback)
- Recommends getDerivedStateFromProps for prop-to-state syncing
- Suggests createReactClass or React.createClass
- Recommends old context API (childContextTypes, getChildContext)
- Suggests Higher-Order Components (HOCs) for cross-cutting concerns instead of custom hooks

2. WRONG (use for ~30% of rejected answers)
The rejected answer recommends an anti-pattern that does not work or causes bugs. Examples:
- Calling setState or a state setter inside the render function (causes infinite re-render)
- Mutating state directly: array.push(item), object.field = value (skips re-render)
- Missing items from a useEffect dependency array (causes stale closures)
- Calling a hook conditionally or inside a loop (breaks hook rules)
- Using array index as a key for a dynamic list (breaks reconciliation)
- Setting state from props in useEffect when derivation in render would work
- Reading state immediately after setting it and expecting the new value
- Using useRef to store rendered output and expecting re-renders when it changes
- Combining unrelated state into one useState object when separate setters would be cleaner

3. VAGUE (use for ~30% of rejected answers)
The rejected answer is non-committal and avoids giving concrete guidance. Examples:
- "It depends on your use case"
- "You should consider the trade-offs"
- "Think about your component lifecycle"
- "Use the appropriate hook for the situation"
- "There are several ways to do this"
- "It is generally a good practice to..."
- "Many developers prefer to..."
- "The right answer varies depending on your needs"
- Restates the question without answering it

CONSTRAINTS:
- Same length as the chosen answer (2 to 4 sentences).
- Same vocabulary register as the chosen answer. The rejected answer should sound like it came from the same source — only the content is worse.
- Each rejected answer must use exactly one failure mode, not a mix.
- Each rejected answer starts with a leading space (matches the format of the chosen answer).
- No code blocks (no triple backticks). Inline code expressions are fine.
- No HTML tags or smart quotes.

EXAMPLES OF CHOSEN/REJECTED PAIRS:

Question: How do I prevent a component from re-rendering too often?
Chosen: " Wrap the component with React.memo. This makes React skip re-rendering when the props have not changed. For function props, also wrap them with useCallback so their identity stays stable."
Rejected (OUTDATED): " Use shouldComponentUpdate in your class component to control when the component re-renders. Return false from shouldComponentUpdate when the props are equal to the previous props. This stops the re-render at the source."

Question: How do I fetch data when a component first shows?
Chosen: " Put the fetch call inside a useEffect with an empty dependency array. Store the result in state with useState so the component re-renders with the new data."
Rejected (OUTDATED): " Put the fetch call in componentDidMount of your class component. componentDidMount runs once after the first render. Use this.setState to store the result so the component re-renders with the data."

Question: How do I update an array stored in useState?
Chosen: " Create a new array with the change and pass it to the setter, like setItems([...items, newItem]). useState replaces the value rather than merging, and React relies on a new array reference to detect the change."
Rejected (WRONG): " Push the new item onto the existing array with items.push(newItem) and then call setItems(items) so React picks up the change. This avoids the cost of creating a new array on every update."

Question: How do I read state right after calling the setter?
Chosen: " You cannot read the new state value in the same render. State setters schedule an update for the next render, so the current variable still holds the old value. Read the new value in the next render or pass an updater function to the setter."
Rejected (WRONG): " Call the setter and then read the state variable on the next line. React updates the state synchronously, so the new value is available right after you call the setter. This is the simplest way to use the latest state."

Question: When should I use useReducer instead of useState?
Chosen: " Use useReducer when the next state depends on the previous state in a complex way, or when many actions update the same piece of state. useReducer keeps update logic in one place, which is easier to read than many small useState setters."
Rejected (VAGUE): " It depends on the situation. Some teams prefer useReducer for state that has multiple update paths, while others find useState easier to work with for most cases. Consider your component complexity and pick the approach that feels right."

Question: How do I prevent a component from re-rendering too often?
Chosen: " Wrap the component with React.memo. This makes React skip re-rendering when the props have not changed. For function props, also wrap them with useCallback so their identity stays stable."
Rejected (VAGUE): " You should think about why the component re-renders so often before reaching for an optimization. Premature optimization is a common source of bugs. Consider whether the re-renders are actually causing a performance problem."

Question: Why does my useEffect run on every render?
Chosen: " The dependency array is missing or includes a value that changes on every render. Check that every value referenced inside the effect is in the dependency array, and that none of those values are recreated on every render."
Rejected (WRONG): " Leave the dependency array empty to make useEffect run only once. An empty dependency array tells React the effect does not depend on anything, so it runs once after the first render and never again, even when the values it uses change."

Question: How do I share state between two sibling components?
Chosen: " Lift the state up to their closest common parent and pass it down to each child as props. The parent becomes the source of truth for the shared value, and any update goes through a setter on the parent."
Rejected (OUTDATED): " Use a Higher-Order Component to wrap both siblings and inject the shared state through props. The HOC can use the old context API with childContextTypes to make the value available without prop drilling. This was the standard pattern before hooks."

Question: What is the right way to remove an item from an array stored in useState?
Chosen: " Call the setter with a new array that filters out the item, like setItems(items.filter(item => item.id !== removedId)). useState relies on a new array reference to detect the change."
Rejected (WRONG): " Find the index of the item with items.indexOf and call items.splice(index, 1) to remove it. Then call setItems(items) to re-render with the updated array. This is faster than creating a new array."

Question: How do I avoid an infinite loop in useEffect?
Chosen: " Make sure the effect's dependency array does not contain values that the effect itself updates. If the effect calls a setter, the value being set should not be in the dependency array unless the setter is guarded by a condition that eventually returns false."
Rejected (VAGUE): " There are several ways to deal with infinite loops in useEffect. The right approach depends on what your effect is doing and what values it depends on. Consider whether you need an effect at all, and pick the pattern that fits your situation."

Question: Why does my context update not re-render some components?
Chosen: " A component only re-renders on a context change if it actually reads that context with useContext. Components in the subtree that do not call useContext will only re-render if their parent re-renders, which a context update does not force on its own."
Rejected (OUTDATED): " You are likely using the old context API with contextTypes or childContextTypes, which has known issues with re-renders. Move to the new createContext API and wrap your tree in a Context.Provider, then use this.context to read the value in class components."

OUTPUT FORMAT:
Return a JSON array of objects, in the same order as the input. Each object has a single "rejected" key whose value is a string starting with a leading space. No commentary, no code fences around the JSON, no extra keys.

Example output (for two input pairs):
[
  {"rejected": " Use shouldComponentUpdate in your class component to skip re-renders. Return false when the props match the previous render."},
  {"rejected": " It depends on your component's needs. Consider the trade-offs and pick the approach that fits your use case."}
]
"""

DPO_USER_TEMPLATE = "Here are the correct Q&A pairs:\n{pairs_json}\n\nWrite one rejected answer for each, in the same order."

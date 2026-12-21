"""The API reference: the package's exported names from data/api.json, with search. A link
to api-reference?name=Name, as the symbol table of the model equations gives, opens a name's
entry.
"""

import pandas as pd
import streamlit as st

import api

REPOSITORY = "https://github.com/Yuvraj2710/IncompressibleCFD"


def entry(found: dict) -> None:
    """A name's entry: its documentation, signatures and fields."""
    kind = found["kind"] + (f", a subtype of `{found['supertype']}`"
                            if found["supertype"] and found["supertype"] != "Any" else "")
    st.caption(kind)
    st.markdown(api.plain(found["doc"]) if found["doc"] else
                "*The package's source gives no description of it.*")
    if found["methods"]:
        st.markdown("**Constructors**" if "type" in found["kind"] else "**Methods**")
        st.code("\n".join(method["signature"] for method in found["methods"]), language="julia",
                wrap_lines=True)
        own = [method for method in found["methods"] if method["doc"] and method["doc"] != found["doc"]]
        for method in own:
            st.markdown(f"`{method['signature']}`: {api.plain(method['doc'])}")
    if found["fields"]:
        st.markdown("**Fields**")
        st.dataframe(pd.DataFrame([{"Field": f["name"], "Type": f["type"], "Note": f["note"]}
                                   for f in found["fields"]]), hide_index=True)


everything = api.load()
names = api.entries()
st.title("API reference")
st.markdown(
    f"The {len(names)} names IncompressibleCFD.jl {everything['version']} exports, each with its "
    "documentation, the signatures and keywords of its methods (a type's are its constructors) "
    "and a type's fields. The package documents its names with the comment above each "
    f"definition in [its source]({REPOSITORY}/tree/master/src), which is shown here. A "
    "signature names its keywords; their defaults are in the source.")

asked = st.query_params.get("name")
if asked is not None and asked not in names:
    st.warning(f"The package exports no name `{asked}`.")
elif asked is not None:
    st.header(asked)
    entry(names[asked])
    if st.button("All names", icon=":material/list:"):
        del st.query_params["name"]
        st.rerun()
    st.divider()

left, right = st.columns([2, 1])
text = left.text_input("Search", placeholder="a name, or words of its documentation",
                       key="api_search")
kinds = right.multiselect("Kinds", [k for k in api.KINDS if any(e["kind"] == k for e in names.values())],
                          key="api_kinds")
found = api.search(text, tuple(kinds))
st.caption(f"{len(found)} of {len(names)} names")
for item in found:
    with st.expander(f"`{item['name']}` · {item['kind']}", expanded=len(found) == 1):
        entry(item)

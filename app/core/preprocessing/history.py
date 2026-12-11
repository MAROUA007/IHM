def add_step(state, step, params, apply=None, fitted=None, summary=None):
    state["history"].append({"step": step, "params": params, "apply": apply, "summary": summary})
    if fitted is not None:
        state["transformers"][step] = fitted


def replay(history, df_new):
    X = df_new.copy()
    for entry in history:
        apply = entry.get("apply")
        if apply is None:
            continue
        X = apply(X)
        if len(X) != len(df_new):
            raise ValueError(f"L'étape « {entry['step']} » a supprimé la saisie : "
                             "sa fonction apply ne doit pas retirer de lignes.")
    return X

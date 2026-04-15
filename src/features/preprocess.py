from sklearn.preprocessing import StandardScaler


def scale_amount(X_train, X_test):
    """
    Scale 'Amount' feature using StandardScaler
    """
    scaler = StandardScaler()

    X_train["Amount"] = scaler.fit_transform(X_train[["Amount"]])
    X_test["Amount"] = scaler.transform(X_test[["Amount"]])

    return X_train, X_test, scaler

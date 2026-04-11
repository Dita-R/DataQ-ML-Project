class FeatureState:
    def __init__(self):
        self.active_columns = []
        self.column_types = {} # Maps column name -> "Numerical" or "Categorical"

    def set_active_columns(self, columns):
        self.active_columns = columns

    def get_active_columns(self):
        return self.active_columns

    def set_column_type(self, col, col_type):
        self.column_types[col] = col_type

    def get_column_type(self, col):
        return self.column_types.get(col)

state_manager = FeatureState()